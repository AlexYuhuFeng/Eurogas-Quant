"""A disrupted LNG cargo or pipeline supply, re-optimised across the whole portfolio (LNG-3).

When a cargo is late, the desk has several ways to land it, each with its own cost, value,
flexibility, risk and knock-on effect on the rest of the portfolio:

* **wait** at its own slot and absorb what the delay costs: the send-out rights of the days
  before it berths are lost (use it or lose it), the tank holds more than the slot's declining
  storage right, and what does not fit in the slot's send-out runs on interruptible capacity
  (where the terminal offers it) after the slot;
* **borrow** LNG in the tank from another terminal user for the days before it berths, send it
  out on those days with the slot's own rights, and return it from the cargo after it berths
  (an in-tank title transfer): the planned send-out is kept;
* **buy** extra firm send-out (and the storage the catch-up needs) for the days after berthing;
* **divert** to another terminal where the book holds a spare slot that matches;
* **swap** terminals with another cargo of the book;
* where the cargo arrives after its arrival window, take the **next free berth gap** (staying),
  or swap **berth turn** with an on-time holder: another cargo of the book (``berth_swap``, its
  cost a knock-on) or another company's ship (``counterparty_swap``, its cost that company's
  negotiated quote); every swap is flagged as needing the terminal's approval;
* and in every case **re-align the hedges** (buy back or sell per hub and month, at short
  notice where the month has stopped trading) and pay **demurrage** where a ship waits past its
  laytime.

A pipeline supply that is curtailed gets the same treatment: absorb (re-hedge the gas that is
not delivered) or cover it from an LNG cargo at the same hub by sending that cargo's gas out
earlier on bought send-out (which changes that cargo's schedule).

Every option is valued against the plan before the disruption, across the whole portfolio
(every supply, every firm delivery obligation), under a few scenarios (the ETA earlier and
later by the spread its confidence allows, prices up and down), and placed on a Pareto
frontier over six objectives:

========================  ==========================================================  =====
objective                 meaning                                                     sense
========================  ==========================================================  =====
``pnl_expected``          P&L change in the base scenario (EUR)                       max
``pnl_worst``             worst P&L change across the scenarios (EUR): the downside   max
``cost``                  cash paid for the option less what the plan already paid    min
``flexibility_mwh``       firm send-out still held spare, less interruptible relied   max
``disrupted_mwh``         energy of supplies operating normally that the option moves min
``contract_breaches``     contracts the option breaks (LNG-4)                         min
========================  ==========================================================  =====

There is no single answer (LNG-4, the owner's 2026-11-25 instruction): every option is a
complete course of action, and the consequences that matter to a trader are explicit flags.

* **Physically impossible** (``feasible`` false, ``reasons``): the tank does not fit the
  storage right and no storage can be bought or used there, energy has no send-out right
  before the tail ends, a target slot is not the book's own. Listed as not possible, never
  chosen.
* **Contract breach** (``breaches``): the option short-delivers a firm obligation (valued at
  the obligation's liquidated damages where the contract data holds them; otherwise the
  shortfall is stated and the penalty is said not to be held), or diverts a cargo whose
  contract gives no diversion right. Such an option stays listed and can be chosen.
* **Disrupts a normal cargo** (``disrupts``): it moves supplies that were running to plan,
  each named with the MWh moved.

Every option is valued at its full cost (LNG-4, the owner's second instruction of
2026-11-25): its **direct** P&L (the cargoes it places, the capacity it buys, the substitute
gas it brings in) and its **opportunity cost**, which the P&L includes and the reader sees
apart, line by line:

* **knock-on** on the book's other cargoes: a cargo of the book that berths later because of
  the option (in turn behind a cargo it diverts there, or in the turn of a cargo it swaps with)
  waits (its demurrage, boil-off and what its later send-out does to hedges and deliveries);
  and a cargo the option moves draws the terminals' shared per-day limits (interruptible or
  bought send-out, storage, in-tank lending) first, so a later cargo finds less left. Such a
  cargo is also flagged under ``disrupts``;
* **capacity forgone**: a spare slot of the book the option uses could have been released or
  used elsewhere (the slot's indicative release value, else the desk's value of a spare slot;
  where neither is held the line says so and adds nothing);
* **storage gas** drawn to cover a delivery is not there in the month it was to be used.

Berths follow each terminal's access rule as a hard constraint (:class:`BerthRule`, the
owner's decision of 2026-11-26): a ship arriving within its arrival window is berthed in turn; a
ship arriving after it loses priority and takes the next free gap without displacing on-time
slot holders, and its laytime starts at berthing. Another company's ship is never costed at its
demurrage: where an option takes its berth turn, the option carries that company's quote (one
total, entered or pending: a quote to obtain, outside the P&L and the recommended set until
entered); where an option makes it berth later otherwise, that is stated and not valued.

So a long-term contracted terminal is not assumed to beat a spot slot (a ``slot`` offer) at
another: both come out of the same valuation. Substitute supply (``SubstituteSource``: gas the
book holds upstream, hub gas moved on transport capacity, storage) covers what an option leaves
short of a delivery obligation, alone or cheapest first, as further options with the same
fields. Every arithmetic line names the price, rate and tariff sources it applied.

The engine then names a recommended set, each with a one-line reason: the best ranked option
that breaks no contract and moves nothing running to plan, the highest expected P&L that
breaks no contract, and the best ranked overall, where these differ. "Best" orders by a score
whose weights are named, editable assumptions used for ordering only::

    score = pnl_expected - risk_weight x (pnl_expected - pnl_worst)
            - disruption_eur_per_mwh x disrupted_mwh - disruption_eur_per_supply x supplies
            + flexibility_eur_per_mwh x flexibility_mwh - breach_eur_per_contract x breaches

with the weights from the firm's approved assumptions (desk standards otherwise, named as
such). Ties go to fewer disrupted supplies, then to the option key, so the result is
deterministic. A trader decides; choosing records the choice and books nothing. A terminal's
berth access rule is a hard constraint, and the result is a ranked list of complete options with
their full cost, never a single answer (docs/DECISIONS.md, D36/D37).

Conventions:

* Time is the gas day; energy MWh; money EUR. A slot is ``days`` gas days from ``start`` with a
  send-out right of ``send_out_mwh_per_day`` each day and a storage right that, for a
  ``linear_decline`` slot (the standard slot of Zeebrugge and others), falls linearly to zero
  over the slot: at the end of slot day ``k`` (0-based) it is ``storage x (days - 1 - k) / days``.
* Storage is checked at the end of each gas day; the send-out of a day is sent before the
  check. Boil-off while a ship waits at anchor is costed at the hub price (it is not taken out
  of the send-out schedule: at most a few tenths of a percent of a cargo, and the schedule
  stays in whole slot days).
* Physical value moved is valued at the hub's month price. Re-hedging aligns the hedges so the
  book's net per hub and month stays what it was: a month that still trades costs the futures
  trade cost per MWh; a month that has stopped trading costs the short-notice premium (BOM or
  day-ahead); a gas day already nominated costs the cash-out premium on the day's price.
  In a scenario, the hedges are re-aligned once for that scenario's physical.
* Energy that cannot be landed (no storage right, no interruptible capacity) is stranded: it
  is infeasible in the base scenario and, in a scenario, valued at the slot's last month price
  less the stranded discount.

Pure: no I/O, no clock (``now`` is in the market). Advice only: nothing is booked, borrowed,
bought, traded or nominated; a person chooses. Money is EUR: a demurrage rate held in another
currency is converted before it reaches the engine (``application/lng_disruption.py``), and
``Supply.demurrage_note`` carries the conversion into the arithmetic.
"""

from __future__ import annotations

from eurogas_quant.lng.disruption._model import (
    CALL_PREFIX,
    COVER_PREFIX,
    IN_TURN,
    LAYTIME_FROM_ARRIVAL,
    LAYTIME_FROM_BERTHING,
    LNG,
    NEXT_FREE_GAP,
    OBJECTIVES,
    PIPELINE,
    RECOMMENDATION_BASES,
    RULE_BASES,
    SPOT_PREFIX,
    SUBSTITUTE_KINDS,
    BerthCall,
    BerthRule,
    CapacityOffer,
    DeskTerms,
    DisruptionError,
    Market,
    Obligation,
    Portfolio,
    SlotTerms,
    SubstituteSource,
    Supply,
    spot_slot,
)
from eurogas_quant.lng.disruption.berths import (
    disrupted,
)
from eurogas_quant.lng.disruption.impact import (
    _direct,
    evaluate,
    planned_landings,
)
from eurogas_quant.lng.disruption.landing import (
    Cover,
    Landing,
    Placement,
    _arrival_at,
)
from eurogas_quant.lng.disruption.optimise import (
    Result,
    cover_options,
    optimise,
)
from eurogas_quant.lng.disruption.ranking import (
    Recommendation,
    pareto,
    rank,
    recommend,
    recommend_set,
)
from eurogas_quant.lng.disruption.scenarios import (
    Option,
    Scenario,
    generate,
)
from eurogas_quant.lng.disruption.serialise import (
    option_dict,
    result_dict,
)

__all__ = [
    "BerthCall",
    "BerthRule",
    "CALL_PREFIX",
    "COVER_PREFIX",
    "CapacityOffer",
    "Cover",
    "DeskTerms",
    "DisruptionError",
    "IN_TURN",
    "LAYTIME_FROM_ARRIVAL",
    "LAYTIME_FROM_BERTHING",
    "LNG",
    "Landing",
    "Market",
    "NEXT_FREE_GAP",
    "OBJECTIVES",
    "Obligation",
    "Option",
    "PIPELINE",
    "Placement",
    "Portfolio",
    "RECOMMENDATION_BASES",
    "RULE_BASES",
    "Recommendation",
    "Result",
    "SPOT_PREFIX",
    "SUBSTITUTE_KINDS",
    "Scenario",
    "SlotTerms",
    "SubstituteSource",
    "Supply",
    "_arrival_at",
    "_direct",
    "cover_options",
    "disrupted",
    "evaluate",
    "generate",
    "optimise",
    "option_dict",
    "pareto",
    "planned_landings",
    "rank",
    "recommend",
    "recommend_set",
    "result_dict",
    "spot_slot",
]
