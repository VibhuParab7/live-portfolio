# The scheduled task

The bot runs as a Claude scheduled task named **Live portfolio bot**, at 9:40 AM and 3:40 PM IST on weekdays
(`CRON_TZ=Asia/Kolkata 40 9,15 * * 1-5`), with phone notifications on. Each run starts a fresh cloud session
that gets these instructions, word for word:

```text
Run one step of the user's "live-portfolio" paper-trading bot. PAPER MONEY ONLY: never place a real order, never open a broker site, never enter a credential. This is a short routine: do the steps in order and nothing else.

Database: the database of Claude artifact 8100e8aa-39a6-407f-a381-198397055a0e. Use whichever artifact database tools this session has: ArtifactData, or db_get, db_list and db_write from the claude-artifacts tools (search with ToolSearch if they are deferred).

1. Shell:
   rm -rf /tmp/lp && git clone -q --depth 1 https://github.com/VibhuParab7/live-portfolio /tmp/lp && mkdir -p /tmp/lp/run
   python3 -c "import numpy" 2>/dev/null || pip install -q --break-system-packages numpy

2. Read the documents desk/state, desk/controls and desk/inbox. With the Write tool create /tmp/lp/run/db.json holding exactly:
   {"state": <the data of desk/state, copied exactly, or null if it does not exist>, "version": <the version number of desk/state, or null>, "paused": <the "paused" value of desk/controls, or false>, "deposits": <the "deposits" array of desk/inbox, or []>}

3. Shell: cd /tmp/lp && python3 bot/paper_bot.py prepare run/db.json
   It prints one line of JSON. If its "idle" value is a sentence, stop here: your final message is that sentence, unchanged.

4. For each list in "quote_batches", in order, call the TradingView tool mcp-tv-get-symbol-data-batch with "symbols" set to that list and "columns" set to ["close","open","high","low"]. Save each result exactly as returned with the Write tool: the first to /tmp/lp/run/q1.json, the second (if there is one) to /tmp/lp/run/q2.json. If the TradingView tool fails, skip these files: the bot falls back to Upstox.

5. Shell: cd /tmp/lp && python3 bot/paper_bot.py run run/db.json run/q*.json
   It writes run/out.json and prints a line starting "MESSAGE: ".
   If it prints an ERROR about the account state not matching its check, copy desk/state again exactly as stored (step 2) and repeat steps 3 to 5 once.
   On any other ERROR, stop: your final message is "Bot error: " followed by the error.

6. Read /tmp/lp/run/out.json. If "ops" is not empty, write all of them to the database in ONE write call, each exactly as given (op, path, ifVersion where present, data). If the write is refused because desk/state changed since you read it, start again from step 2, once.

7. Your final message is the text after "MESSAGE: ", unchanged, and nothing else. It is what the user receives on their phone.
```

The task runs in the cloud, so the computer can be off. It uses the Claude plan's usage: two short runs per
trading day.
