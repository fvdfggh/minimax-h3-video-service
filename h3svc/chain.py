"""Chain-aware segment scheduling, ported from the director's ``chain_sched``.

A **card** here is a replica (one full model copy on one GPU), so this is data
parallelism: segments of one series hop cards, nothing is split across cards.

The rules are the director's (``h3mg/chain_sched.py``), kept gate for gate:

* Segments that do not reference the previous one start a **new chain**; a
  chain is one task, and within a chain segments run in strict timeline order
  (segment ``k+1`` may only start once ``k`` has been given a card).
* An unbound chain waits in a queue ordered by remaining work (LPT) and takes
  the least loaded **completely idle** card when it reaches the head.
* A bound chain runs on its own cards; when they are all busy it may **borrow**
  an idle card only if ``auto`` + sealed + (queue empty or ``borrow_loose``) +
  on demand + the chain's **last segment has not started** +
  ``len(free) > len(pending)`` (every not-yet-started chain keeps a card).
* Cards are returned when the chain's last segment starts (``_return_joined``)
  and detached when the chain has no dispatchable segment left
  (``_detach_card``), which puts the card back in the shared pool.
* **Decode handoff**, the director's 2026-10-19 split: the sampling side owns
  the decision.  A card is *announced* (:meth:`_announce_locked`) when it can
  never be dispatched again -- sampling has no demand at all (:meth:`_no_demand`:
  queue empty and every live chain's next segment is already on a card) -- or
  when it is genuinely spare mid-run: idle, unowned by any live chain, and
  every not-yet-started chain still has an idle card
  (:meth:`_spare_for_decode`).  The second rule is what keeps cards from
  sitting idle while the remaining chains sample.  An external consumer -- the
  series' decode workers -- takes an announced card exclusively with
  :meth:`pop_idle_card` (``_reserved``: sampling stops seeing it) and returns
  it with :meth:`give_back_card`.  Announcement is not exclusivity: with no
  consumer around, sampling still uses the card.

Differences from the director, and why:

* ``seal()`` still exists (the handoff eligibility gate), but a series is fully
  known up front, so it is called once right after the segment tasks start.
* There is no in-flight gate: segments are asyncio tasks, not 19 threads.
* The decode consumer is the series itself (``pipelines/series.py``).  The
  handoff machinery is the director's follow-decode, but h3svc starts its
  decode workers only **after every segment has sampled**: the job runs a pure
  TE phase, a pure DiT phase and then a pure VAE phase, and a card never swaps
  between DiT streaming and a decode mid-chain.

A card is only usable when no other job is on it: JobManager reports that via
``replica_available`` and the series **claims** borrowed cards so the submit()
router stops handing new jobs to them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Sequence

from .util import monotonic

log = logging.getLogger(__name__)

POLICY_SERIAL = "serial"
POLICY_AUTO = "auto"

WAIT_S = 0.05


def build_chains(needs: Sequence[bool]) -> list[list[int]]:
    """``needs[i]`` = segment ``i`` pins the previous one -> chains of positions."""
    chains: list[list[int]] = []
    current: list[int] = []
    for pos, wants in enumerate(needs):
        if pos > 0 and wants and current:
            current.append(pos)
        else:
            if current:
                chains.append(current)
            current = [pos]
    if current:
        chains.append(current)
    return chains


class ChainScheduler:
    """Incremental-free port: observe every segment, then hand out cards."""

    def __init__(
        self,
        manager: Any,
        cards: Sequence[int],
        *,
        home: int,
        token: str,
        weights: Sequence[float] | None = None,
        policy: str = POLICY_AUTO,
        borrow_loose: bool = True,
        ondemand: bool = True,
        lpt: bool = True,
        timeout: float | None = None,
        serial: bool = False,
        should_cancel: Callable[[], None] | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.manager = manager
        self.cards = [int(c) for c in cards]
        self.home = int(home)
        self.token = str(token)
        self.weights = list(weights) if weights is not None else None
        self.policy = policy
        self.borrow_loose = borrow_loose
        self.ondemand = ondemand
        self.lpt = lpt
        self.timeout = timeout
        #: 成品 (``x0_lag`` final) chains wait for the upstream latent, so a
        #: chain samples at most one segment at a time and never needs more than
        #: one card at once; its other idle cards are spare for decode.
        self.serial = serial
        self._should_cancel = should_cancel
        self._event = on_event or (lambda message: None)

        self._cv = asyncio.Condition()
        self._chains: list[list[int]] = []
        self._chain_of: dict[int, int] = {}
        self._cursor: dict[int, int] = {}
        self._submitted: dict[int, int] = {}
        self._finished: dict[int, int] = {}
        self._bound: dict[int, int] = {}
        self._joined: dict[int, set[int]] = {}
        self._bound_by_card: dict[int, set[int]] = {}
        #: segments a selection run never samples: no card, but they finish (and
        #: unblock the next segment) as soon as their cache is read
        self._skipped: set[int] = set()
        self._pending: list[int] = []
        self._on_card: dict[int, int] = {c: 0 for c in self.cards}
        self._card_of_pos: dict[int, int] = {}
        self._load: dict[int, float] = {c: 0.0 for c in self.cards}
        self._claimed: set[int] = set()
        self._sealed = False
        # "on the counter, nobody took it yet" vs "outside consumer holds it"
        self._handoff: list[int] = []
        self._reserved: set[int] = set()

    # ------------------------------------------------------------- topology
    def observe_all(self, needs: Sequence[bool]) -> None:
        """Register every segment (the whole series is known up front)."""
        self._chains = build_chains(needs)
        for cid, chain in enumerate(self._chains):
            self._submitted[cid] = len(chain)
            for pos in chain:
                self._chain_of[pos] = cid

    @property
    def chains(self) -> list[list[int]]:
        return [list(chain) for chain in self._chains]

    def describe(self) -> str:
        parts = []
        for cid, chain in enumerate(self._chains):
            cards = self._cards_of(cid)
            tag = f"+卡{sorted(self._joined[cid])}" if self._joined.get(cid) else ""
            parts.append(f"#{cid} 段{chain[0] + 1}-{chain[-1] + 1}({len(chain)})→卡{cards}{tag}")
        return f"链调度 {self.policy}：{len(self._chains)} 个任务 [{'; '.join(parts)}]"

    # --------------------------------------------------------------- helpers
    def _w(self, pos: int) -> float:
        if self.weights is None or pos >= len(self.weights):
            return 1.0
        return float(self.weights[pos])

    def _live(self, cid: int) -> bool:
        return self._submitted.get(cid, 0) > self._finished.get(cid, 0)

    def _available(self, card: int) -> bool:
        """This series may run on ``card``: its own replica or an unclaimed free one.

        A card reserved by an external consumer (decode) is invisible to
        sampling -- the same rule as the director's ``_card_idle``.
        """
        if card in self._reserved:
            return False
        if card == self.home:
            return True
        return bool(self.manager.replica_available(card, self.token))

    def _card_idle(self, card: int) -> bool:
        if self._on_card.get(card, 0) != 0:
            return False
        if any(self._live(cid) for cid in self._bound_by_card.get(card, ())):
            return False
        return self._available(card)

    def _cards_of(self, cid: int) -> list[int]:
        cards = set(self._joined.get(cid) or ())
        primary = self._bound.get(cid)
        if primary is not None:
            cards.add(primary)
        return sorted(cards)

    def _remaining(self, cid: int) -> float:
        chain = self._chains[cid]
        return float(sum(self._w(pos) for pos in chain[self._cursor.get(cid, 0):]))

    def _tail_pending(self, cid: int) -> bool:
        chain = self._chains[cid]
        if not chain:
            return False
        # a skipped tail segment never takes a card; it must still count as
        # started or a borrowed card is parked on the chain until the job ends
        return chain[-1] not in self._card_of_pos and chain[-1] not in self._skipped

    def _chain_has_dispatchable(self, cid: int) -> bool:
        chain = self._chains[cid]
        cursor = self._cursor.get(cid, 0)
        if cursor >= len(chain):
            return False
        return chain[cursor] not in self._card_of_pos

    def _is_next_in_chain(self, pos: int, cid: int) -> bool:
        chain = self._chains[cid]
        cursor = self._cursor.get(cid, 0)
        return cursor < len(chain) and chain[cursor] == pos

    def _enqueue(self, cid: int) -> None:
        if not self.lpt:
            self._pending.append(cid)
            return
        work = self._remaining(cid)
        at = 0
        while at < len(self._pending) and self._remaining(self._pending[at]) >= work:
            at += 1
        self._pending.insert(at, cid)

    def _join(self, cid: int, card: int) -> None:
        self._joined.setdefault(cid, set()).add(card)
        self._event(f"链 #{cid} 并入卡 {card}")

    def _return_joined(self, cid: int) -> None:
        for card in list(self._joined.pop(cid, ()) or ()):
            holders = self._bound_by_card.get(card)
            if holders is not None:
                holders.discard(cid)
                if not holders:
                    self._bound_by_card.pop(card, None)

    def _detach_card(self, cid: int, card: int) -> None:
        holders = self._bound_by_card.get(card)
        if holders is not None:
            holders.discard(cid)
            if not holders:
                self._bound_by_card.pop(card, None)
        joined = self._joined.get(cid)
        if joined and card in joined:
            joined.discard(card)
            if not joined:
                self._joined.pop(cid, None)
        if self._bound.get(cid) == card:
            self._bound.pop(cid, None)
            self._event(f"链 #{cid} 已无可分配的新段 ⇒ 主卡 {card} 弹回队列")

    def _take(self, pos: int, card: int, cid: int) -> int:
        if card != self.home and card not in self._claimed:
            if not self.manager.claim_replica(card, self.token):
                raise RuntimeError(f"replica {card} became busy while scheduling segment {pos}")
            self._claimed.add(card)
        self._on_card[card] = self._on_card.get(card, 0) + 1
        self._load[card] = self._load.get(card, 0.0) + self._w(pos)
        self._card_of_pos[pos] = card
        chain = self._chains[cid]
        try:
            self._cursor[cid] = chain.index(pos) + 1
        except ValueError:  # pragma: no cover - positions are unique
            self._cursor[cid] = self._cursor.get(cid, 0) + 1
        self._bound_by_card.setdefault(card, set()).add(cid)
        return card

    async def _wait(self) -> None:
        if self._should_cancel is not None:
            self._should_cancel()
        try:
            await asyncio.wait_for(self._cv.wait(), WAIT_S)
        except asyncio.TimeoutError:
            pass

    def _borrow_allowed(self, cid: int) -> bool:
        return (
            self.policy == POLICY_AUTO
            and self._sealed
            and (not self._pending or self.borrow_loose)
            and self.ondemand
            and self._tail_pending(cid)
        )

    # ------------------------------------------------------ decode handoff
    async def seal(self) -> None:
        """All segments are submitted; from here cards may be announced."""
        async with self._cv:
            if not self._sealed:
                self._sealed = True
                self._event("链调度：提交已全部结束（队列完毕）⇒ 空卡可按需交给解码")
                self._announce_locked()
            self._cv.notify_all()

    @property
    def sealed(self) -> bool:
        return self._sealed

    def _no_demand(self) -> bool:
        """Sampling has no segment waiting for a card. **Lock callers only.**

        Queue empty, and every live chain's next segment is already on a card
        (or the chain is at its end).  Then handing a card out needs no yield:
        cards still needed later are supplied by "whoever finishes releases".
        """
        if self._pending:
            return False
        for cid in list(self._submitted):
            if not self._live(cid):
                continue
            chain = self._chains[cid]
            cur = self._cursor.get(cid, 0)
            if cur >= len(chain):
                continue
            if chain[cur] not in self._card_of_pos:
                return False
        return True

    def _handoffable(self, card: int) -> bool:
        """This series may offer ``card`` to a decode consumer.

        The director offers any of its ``n_cards``; here the pool is shared with
        other jobs, so a foreign card may be offered only when no job owns it.
        """
        if card == self.home or card in self._claimed:
            return True
        return bool(self.manager.replica_available(card, self.token))

    def _handoff_ok(self, card: int) -> bool:
        """``card`` could be handed to a decode worker right now. Lock callers only.

        Two ways a card qualifies:

        * the director's ``_can_hand_off``: sealed, something has finished (a
          card only becomes "idle" by finishing a segment, not by never having
          work), not reserved, no segment running (the authoritative
          ``_card_of_pos`` table), and sampling has no demand at all;
        * **mid-sampling**: the card is completely idle and unowned by any live
          chain (``_card_idle``) and every not-yet-started chain still has an
          idle card of its own.  A card in that state would otherwise sit idle
          until sampling's tail, so decoding on it costs the chains nothing.
        """
        if not self._sealed:
            return False
        if not any(self._finished.values()):
            return False
        if card in self._reserved:
            return False
        if not self._handoffable(card):
            return False
        if self._on_card.get(card, 0) != 0:
            return False
        if card in self._card_of_pos.values():
            return False
        return self._no_demand() or self._spare_for_decode(card)

    def _spare_for_decode(self, card: int) -> bool:
        """``card`` is idle and no live chain can claim it next. Lock callers only.

        An unbound chain takes any idle card; keeping one idle card per pending
        chain is the same margin the borrow rule uses (``len(free) > pending``).
        A bound chain only ever takes cards from its own set, and a card in a
        live chain's set is not ``_card_idle`` -- so it cannot be stolen here.
        """
        if self.serial and self._serial_spare(card):
            return True
        if not self._card_idle(card):
            return False
        pending = [cid for cid in self._submitted
                   if self._live(cid) and cid not in self._bound]
        spare = [c for c in self.cards if c != card and self._card_idle(c)]
        return len(spare) >= len(pending)

    def _serial_spare(self, card: int) -> bool:
        """A 成品 chain samples serially, so all but one of its cards are spare.

        The chain keeps every card it joined, which makes those cards invisible
        to ``_card_idle``; but with ``x0_lag`` final it can only ever have one
        segment on a card.  ``card`` is spare when it belongs to the single live
        chain, nothing runs on it, and the chain still holds another card it can
        dispatch the next segment to.  Only one chain qualifies: with two serial
        chains the one-card reserve per chain is the normal rule's job.
        """
        if len(self._chains) != 1 or not self._live(0) or 0 not in self._bound:
            return False
        if card not in self._cards_of(0) or self._on_card.get(card, 0) != 0:
            return False
        free = [c for c in self._cards_of(0)
                if c != card and self._on_card.get(c, 0) == 0 and c not in self._reserved]
        return bool(free)

    def _can_hand_off(self, card: int) -> bool:
        return card not in self._handoff and self._handoff_ok(card)

    def _announce_locked(self, card: int | None = None) -> None:
        """Put eligible cards on the counter. **Lock callers only.**

        ``card`` given: judge only that one (a segment just finished).
        ``None``: scan everything (``seal`` and ``give_back_card``).  The card
        is *not* reserved here -- sampling may still take it; exclusivity
        happens when a consumer pops it.
        """
        if self._handoff:
            # drop stale entries: sampling may have used the card since
            self._handoff = [k for k in self._handoff if self._handoff_ok(k)]
        cands = [card] if card is not None else list(self.cards)
        for k in cands:
            if k not in self.cards or not self._can_hand_off(k):
                continue
            self._handoff.append(k)
            self._event(f"链调度：卡 {k} 挂到候选名单（队列空 + 所有在跑的段都已有卡）")
        if self._handoff:
            self._cv.notify_all()

    async def pop_idle_card(self, timeout: float | None = None,
                            final_only: bool = False) -> int | None:
        """A decode worker asks for a card; ``None`` on timeout / no card.

        Re-validates at pop time: the card may have been taken back by
        sampling or claimed by another consumer since it was announced.

        ``final_only`` asks for a card the chain can never dispatch to again
        (``_no_demand``): the consumer may then drop its resident DiT window,
        because nothing will re-stream it.  While sampling still runs a spare
        card is offered too, but decoding there must keep the window intact for
        the next segment.
        """
        deadline = None if timeout is None else monotonic() + float(timeout)
        async with self._cv:
            while True:
                self._handoff = [k for k in self._handoff if self._handoff_ok(k)]
                for card in list(self._handoff):
                    if final_only and not self._no_demand():
                        continue
                    self._handoff.remove(card)
                    if card != self.home and card not in self._claimed:
                        # the series owns it for the rest of the job: submit()
                        # must not route another job onto the decode card
                        if not self.manager.claim_replica(card, self.token):
                            continue
                        self._claimed.add(card)
                    self._reserved.add(card)
                    self._event(f"链调度：卡 {card} 被解码领走（采样暂时看不见）")
                    return card
                if deadline is not None and monotonic() >= deadline:
                    return None
                try:
                    await asyncio.wait_for(self._cv.wait(), WAIT_S)
                except asyncio.TimeoutError:
                    pass

    async def give_back_card(self, card: Any) -> None:
        """A decode worker is done with ``card``; sampling sees it again."""
        index = self._card_index(card)
        if index is None:
            return
        async with self._cv:
            if index in self._handoff:
                self._handoff.remove(index)
            if index in self._reserved:
                self._reserved.discard(index)
                self._event(f"链调度：卡 {index} 从解码还回采样池")
            # still sealed and demand-free -> offer it again right away
            self._announce_locked(index)
            self._cv.notify_all()

    @property
    def handed_off_cards(self) -> list[int]:
        return list(self._handoff)

    @property
    def reserved_cards(self) -> list[int]:
        return sorted(self._reserved)

    @staticmethod
    def _card_index(card: Any) -> int | None:
        try:
            if isinstance(card, int):
                return card
            text = str(card)
            return int(text.rsplit(":", 1)[-1]) if ":" in text else int(text)
        except (TypeError, ValueError):
            return None

    # -------------------------------------------------------------- acquire
    async def acquire(self, pos: int) -> int:
        """Give segment ``pos`` a card. May block (queue, chain order, card)."""
        pos = int(pos)
        cid = self._chain_of.get(pos)
        if cid is None:
            return self.home
        deadline = None if self.timeout is None else monotonic() + float(self.timeout)
        async with self._cv:
            while True:
                if not self._is_next_in_chain(pos, cid):
                    # chain order is not negotiable: a later segment would pin a
                    # prefix that does not exist yet
                    if deadline is not None and monotonic() >= deadline:
                        self._event(f"段 #{pos + 1} 等链内顺序超时 ⇒ 兜底放行")
                        return self._take(pos, self._bound.get(cid, self.home), cid)
                    await self._wait()
                    continue
                if cid in self._bound:
                    mine = self._cards_of(cid)
                    candidates = [c for c in mine
                                  if self._on_card.get(c, 0) == 0 and self._available(c)]
                    if candidates:
                        return self._take(pos, min(candidates, key=lambda c: self._load[c]), cid)
                    if self._borrow_allowed(cid):
                        free = [c for c in self.cards
                                if c not in mine and self._card_idle(c)]
                        # every chain that has not started keeps a card
                        if free and len(free) > len(self._pending):
                            card = min(free, key=lambda c: self._load[c])
                            self._join(cid, card)
                            return self._take(pos, card, cid)
                else:
                    if cid not in self._pending:
                        self._enqueue(cid)
                    if self._pending and self._pending[0] == cid:
                        free = [c for c in self.cards if self._card_idle(c)]
                        if free:
                            card = min(free, key=lambda c: self._load[c])
                            self._bound[cid] = card
                            self._pending.pop(0)
                            self._event(f"卡 {card} 空出 ⇒ 从队列取任务 #{cid}（段 #{pos + 1} 起）")
                            return self._take(pos, card, cid)
                if deadline is not None and monotonic() >= deadline:
                    card = self._bound.get(cid, self.home)
                    self._event(f"段 #{pos + 1} 等卡超时 ⇒ 兜底回卡 {card}")
                    return self._take(pos, card, cid)
                await self._wait()

    async def release(self, pos: int) -> None:
        """Segment's work on its card is done (sampling finished)."""
        pos = int(pos)
        async with self._cv:
            card = self._card_of_pos.pop(pos, None)
            if card is not None:
                self._on_card[card] = max(0, self._on_card.get(card, 0) - 1)
            cid = self._chain_of.get(pos)
            if cid is not None:
                self._finished[cid] = self._finished.get(cid, 0) + 1
                if self.ondemand and not self._tail_pending(cid):
                    # the last segment has started: no more "next pour" -> hand
                    # borrowed cards back instead of parking them on this chain
                    self._return_joined(cid)
                if (card is not None and self.ondemand
                        and not self._chain_has_dispatchable(cid)):
                    self._detach_card(cid, card)
            # this release may be the moment the card can never be dispatched
            # again -> offer it to the decode workers. Scan every card, not just
            # this one: a card that never ran a segment (all cache hits) only
            # becomes announceable when demand disappears.
            if card is not None:
                self._announce_locked()
            self._cv.notify_all()

    async def skip(self, pos: int) -> None:
        """Segment ``pos`` will not sample; mark it finished without a card.

        A 「选择运行」 request renders only the checked segments.  The others still
        hold their timeline position: they wait for their chain turn (their
        predecessor's prefix must exist first), then step the cursor forward so
        the next segment can be dispatched, and count as finished for the LPT
        estimate and the decode-handoff gate.  Skipping out of chain order would
        let a downstream segment start against a prefix nobody produced yet.
        """
        pos = int(pos)
        cid = self._chain_of.get(pos)
        if cid is None:
            return
        async with self._cv:
            while not self._is_next_in_chain(pos, cid):
                await self._wait()
            chain = self._chains[cid]
            try:
                self._cursor[cid] = chain.index(pos) + 1
            except ValueError:  # pragma: no cover - positions are unique
                self._cursor[cid] = self._cursor.get(cid, 0) + 1
            self._skipped.add(pos)
            self._finished[cid] = self._finished.get(cid, 0) + 1
            if self.ondemand and not self._tail_pending(cid):
                self._return_joined(cid)
            self._announce_locked()
            self._cv.notify_all()

    @property
    def claimed(self) -> set[int]:
        return set(self._claimed)
