# live-portfolio

The NSE Predictor's MAXO strategy, traded live on paper money. A bot buys and sells Nifty 50 stocks twice
every NSE trading day from the cloud, keeps a full account (balance, holdings, orders, P&L after Zerodha
charges), and sends a phone notification each time it trades. A trading-terminal style app shows it all,
live.

**Paper trading only.** There is no broker in this repository and nothing here can place a real order.

![The app: account value, the bot's profit against the same money in the Nifty 50, a live ticker tape and the holdings](docs/screenshot-home.png)

<sub>Screenshots show sample data: the bot's own code replayed on real prices from 23 Oct to 9 Dec 2026, with
₹25,000 added on day 12. The live account starts on 14 Dec 2026 with ₹1,00,000.</sub>

## What happens every trading day

| Time (IST) | The bot |
|---|---|
| 9:40 AM | Fills the orders queued at the last close at the live price (TradingView), 0.05% worse than the quote. Checks the resting target sells against the day's open and high so far. Sends a notification: *Bought 13 for ₹98,215: NTPC 25 @ 297.90, TMPV 28 @ 264.35, ...* |
| 3:40 PM | Checks the target sells against the day's high. Replays every Nifty 50 stock 2,000 times, ranks them, and queues tomorrow's buys (and, on a review day, the sales). Records the day's account value next to the Nifty. |

Weekends and NSE holidays are skipped (25 Dec 2026 and 26 Jan 2027 are already known; on any other closed day
the price data shows no session). A missed run catches up at the next one.

**Your laptop can be closed.** The bot runs as a Claude scheduled task in Anthropic's cloud. The app is a
Claude artifact page: open it on the phone or the laptop whenever you like.

## The strategy

The rules come from [vibhu-nse-predictor-skill](https://github.com/VibhuParab7/vibhu-nse-predictor-skill),
the NSE port of Jake Schincariol's trader-timemachine, and from its MAXO optimiser, which searched pick
direction, replay pool, holding style, review period, slots, target and stop over 5 years of point-in-time
Nifty 50 data and kept the settings that were best on average across start dates and neighbouring settings.

1. **Signal.** After each close, every Nifty 50 stock's next 5 sessions are replayed 2,000 times, each future
   day drawn whole from the stock's last 120 daily bars. The *lean* is the share of replays that reached the
   buy-side bracket (half the expected 5-day move) before the sell-side one, less one half.
2. **Pick: contrarian.** Buy the stocks that lean hardest to the **sell** side (the replays' oversold names
   tend to bounce). Only leans below zero are bought.
3. **Sizing: about ₹7,500 a stock.** Whole shares as close to ₹7,500 as possible, never outside
   ₹6,000–9,500, so ₹1 lakh holds 13 stocks. Slots = account value ÷ ₹7,500, at most 20; money beyond that
   waits as cash. Stocks where no whole number of shares fits (one share of MARUTI, ULTRACEMCO or BAJAJ-AUTO
   costs more than ₹9,500) are skipped.
4. **Exit 1: target.** A resting sell (like a GTT) at the entry price + 6 × ATR(14). No stop-loss.
5. **Exit 2: review.** Every 20 sessions, sell at the next open whatever is no longer in the top 2 × slots,
   and buy replacements the same morning.
6. **Costs.** Zerodha delivery charges on every order: STT 0.1% on each side, stamp duty 0.015% on buys,
   DP ₹15.93 per sale, exchange 0.00297%, SEBI ₹10 a crore, GST 18% on exchange and SEBI fees. No brokerage.

### Backtest of these exact rules

The bot's own code (`bot/paper_bot.py`), run day by day over history by `research/backtest_live.py`: ₹1 lakh,
fills at each day's open, point-in-time index membership, all charges.

| Period (to 9 Dec 2026) | Bot | Nifty 50 | Worst dip | Trades | Won |
|---|---:|---:|---:|---:|---:|
| 5 years | **+₹82,826** (+82.8%) | +₹48,219 (+48.2%) | −₹26,194 (14.8%) | 176 | 81% |
| 3 years | +₹30,250 (+30.3%) | +₹24,220 (+24.2%) | −₹17,906 (15.6%) | 98 | 70% |
| 2 years | +₹11,694 (+11.7%) | +₹5,209 (+5.2%) | −₹13,737 (12.0%) | 63 | 60% |
| 1 year | +₹15,270 (+15.3%) | +₹11 (0.0%) | −₹14,530 (14.3%) | 39 | 72% |
| 180 days | +₹9,057 (+9.1%) | +₹12,097 (+12.1%) | −₹12,048 (10.8%) | 21 | 76% |
| 90 days | +₹7,816 (+7.8%) | +₹9,851 (+9.9%) | −₹4,690 (4.7%) | 14 | 86% |

Every 1-year stretch in those 5 years (50 start dates, 20 sessions apart): median +₹12,093, worst −₹5,073,
4% lost money, 76% beat the Nifty (whose median was +₹8,438). In the MAXO search
(13 fixed slots), the settings chosen on the first two thirds of the 5 years were these same ones, and they beat
the Nifty on the last third, which they had not seen. The last 90 and
180 days trailed the Nifty. A backtest is no promise; the live account is the real test.

![The Strategy tab: the rules, the backtest table and the latest ranks](docs/screenshot-strategy.png)

## The app

One page with five tabs, built as a Claude artifact (it reads the bot's account from the artifact's
database and live prices from your TradingView connector):

- **Holdings**: quantity, average price, live price, day change, P&L, progress to the target, and anything
  queued for the next open.
- **Orders**: every buy and sale with time, price, value, charges and why (signal, target, review).
- **P&L**: total, realised and unrealised P&L, win rate, daily P&L bars, charges itemised the way a
  contract note shows them, and every closed trade.
- **Strategy**: the rules, the backtest above, and the ranks at the last close.
- **Activity**: each run of the bot, money added, pauses.

At the top: the account value, all-time and today's P&L, the available balance with **Add money** (any amount
of timepass money; the bot counts it from its next run), and **Pause bot**. A ticker tape scrolls the
holdings' live prices. In the Claude desktop app it can be installed as a Mac app that shows the account value
in the menu bar and a notification when the bot trades.

<img src="docs/screenshot-phone.png" width="300" alt="The app on a phone: account value, figures, chart and a compact holdings list">

## How it is built

```
 Claude scheduled task (cloud), 9:40 AM and 3:40 PM IST, Mon-Fri
   1. git clone this repository
   2. read desk/state, desk/controls, desk/inbox      <- the artifact's database
   3. python3 bot/paper_bot.py prepare run/db.json     -> what is due, which quotes it needs
   4. TradingView MCP: mcp-tv-get-symbol-data-batch    -> live prices
   5. python3 bot/paper_bot.py run run/db.json run/q1.json
        daily bars from Upstox, the time machine's leans, the risk gate, fills, charges
   6. write desk/state (+ log/<date>-o or -c) in one call, guarded by the state's version
   7. final message -> push notification on the phone

 Claude artifact page (app/index.html)
   reads desk/state, log/*, desk/inbox, strategy/maxo; live prices from TradingView MCP
   writes desk/inbox (Add money) and desk/controls (Pause)
```

- **The bot is one deterministic script** (`bot/paper_bot.py`, standard library plus NumPy). The scheduled
  task only moves data between the database, TradingView and the script, so a run cannot improvise trades.
- **The engine is vendored** from vibhu-nse-predictor-skill 1.1.0 (`engine/`): Upstox data with
  corporate-action adjustment, the vectorised swing replay (identical to the time machine's, checked to the
  5th decimal against the backtest's leans) and Zerodha's charges.
- **Safe to re-run.** The state records the last open and close it processed, so a repeated run does
  nothing; writes are refused if the state changed since it was read; a checksum catches a state copied
  wrongly between the database and the script.
- **Catches up.** A missed close is processed at the next run with the highest high since (a resting target
  would have filled), and a missed morning is filled at the next run's price.
- **Splits and bonuses** are detected from the adjusted price history and applied to the holding
  (more shares at a lower price, same value).
- **Prices are sanity-checked.** A live price more than 25% from the last close is not trusted alone;
  Upstox's latest 5-minute bar is the backup. If Upstox has not published a stock's close at 3:40 PM,
  TradingView's day bar fills in.

### Borrowed from trader-skill

[jakeschincariol/trader-skill](https://github.com/jakeschincariol/trader-skill) is a set of US-market trading
skills (broker, risk, budget, alerts, ...). Three of its ideas fit the NSE bot and were rebuilt for it:

- **trader-risk's pre-trade gate**: every order passes `risk_check()` or is blocked with reasons (paper
  account, cash including charges, the ₹6,000–9,500 size band, free slots, no duplicates, no shorting, a
  daily order cap, a block list). Blocked orders show in the app with the reason.
- **trader-broker's paper-first stance and audit trail**: there is no live mode at all, and every order is
  stored with its price, charges and reason.
- **trader-alerts' exchange calendar**: weekends and known NSE holidays are skipped, and the market data has
  the last word on whether a session happened.

The rest (US brokers, SEC filings, congressional trades, US tax lots) does not apply to Indian paper trading
and was left out.

## Repository

```
bot/paper_bot.py            the bot: account state, the two phases, risk gate, charges, sizing, CLI
bot/test_paper_bot.py       21 tests: money, sizing, the state check, both phases, whole runs, catch-up
engine/                     vendored from vibhu-nse-predictor-skill 1.1.0 (data, time machine, strategy)
research/backtest_live.py   the backtest of the exact live rules; results.json is its output
app/index.html              the app (published as a Claude artifact)
docs/scheduled-task.md      the scheduled task's instructions, word for word
```

Run the tests and the backtest:

```bash
pip install numpy
python3 -m unittest bot/test_paper_bot.py
python3 research/backtest_live.py          # fetches 6 years of daily bars from Upstox the first time
```

See what the bot would do right now, without writing anything:

```bash
echo '{"state": null, "deposits": [{"id": "initial", "amount": 100000}]}' > /tmp/db.json
python3 bot/paper_bot.py prepare /tmp/db.json
```

## The story so far

1. **NSE Time Machine.** Jake Schincariol's trader-timemachine, rebuilt for NSE: 5-minute bars from 9:15 AM
   to 3:30 PM IST, Indian price steps, Zerodha charges, a Nifty 50 scanner and a local app
   ([vibhu-nse-predictor-skill](https://github.com/VibhuParab7/vibhu-nse-predictor-skill)).
2. **Backtests.** 180 days of the intraday reading, then daily charts: the 5-day swing lean, read
   contrarian, was the part with an edge.
3. **Contrarian 8.** A free search over the daily rules found 8 slots, a 60-bar pool, a 10-session review
   and a +4 ATR target; it went into NSE Predictor 1.1 with a portfolio backtester.
4. **MAXO.** The backtester's optimiser, run over 5 years with 13 slots of about ₹7,500 for ₹1 lakh, chose a
   120-bar pool, a 20-session review and a +6 ATR target, with no stop.
5. **live-portfolio.** Those settings trade live on paper from 14 Dec 2026, in the cloud, with this app.

## Fine print

This is a learning project. Paper trading ignores things real trading meets: fills at the quoted price for
any size, no partial fills or circuit limits, no taxes (short-term capital gains), and a scheduled run that
can be minutes late. Nothing here is investment advice. Market data: Upstox (daily bars) and TradingView
(live quotes, through the TradingView MCP connector).

MIT licence. Copyright (c) 2026 Vibhu Parab; the time machine is Jake Schincariol's
(github.com/Jakeschincariol/day-trader-skill).
