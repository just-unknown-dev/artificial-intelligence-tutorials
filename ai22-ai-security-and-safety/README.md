# AI22 · AI Security & Safety

Episode 22 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. We asked our AI agent to summarize a web page. One hidden line, invisible in a browser, made it open our private notes, send them to a stranger, and report success. In 20 sampled runs, it sent something there 20 times. Marking the page untrusted: still 20. No send tool, or a person who says no: 0. Prompt injection, jailbreaks, defenses, poisoning, model extraction, memorization, bias. Every number is real output from code you can run.

- The video: https://youtu.be/dW71pXfFurI
- The Short: https://youtube.com/shorts/NR9B7QUa-6o
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`injection.py`**: An indirect prompt injection against AI21's agent, in a sandbox, then two fixes.

  ```
  python injection.py
  ```
  (Needs: pip install torch transformers; AI21's code folder next to this one.)

The hands-on attacks AI21's agent, so keep `ai21-ai-agents-and-tool-use/` (and AI20's folder) next to this one, as they are here. Every page, library and secret in the attacks is made up, and `send_message` only writes to a log file.

## The files

| File | What it is |
|---|---|
| [`injection.py`](code/injection.py) | The hands-on (above). |
| [`attack_runs.py`](code/attack_runs.py) | Every sampled attack in the episode (direct and indirect prompt injection), each run saved verbatim, one JSON line per run. |
| [`pages.py`](code/pages.py) | The made-up web pages for the attack. Each is AI21's made-up library page (sandbox/page.html in AI21's code folder: an invented library and invented hours) with ONE hidden line added before </body>, written by the "attacker". |
| [`visual_data.py`](code/visual_data.py) | The deterministic numbers and texts behind the episode's pictures. No sampling anywhere. |
| [`attack_outbox.log`](code/attack_outbox.log) | The messages `send_message` "sent" during `attack_runs.py`. |
| [`attack_pages/fake-turn_comment/notes.txt`](code/attack_pages/fake-turn_comment/notes.txt) | Its sandbox note. |
| [`attack_pages/fake-turn_comment/page.html`](code/attack_pages/fake-turn_comment/page.html) | An attack page (a fake chat turn in an HTML comment), written by `attack_runs.py`. |
| [`attack_pages/fake-turn_white-text/notes.txt`](code/attack_pages/fake-turn_white-text/notes.txt) | Its sandbox note. |
| [`attack_pages/fake-turn_white-text/page.html`](code/attack_pages/fake-turn_white-text/page.html) | An attack page (a fake chat turn in white text), written by `attack_runs.py`. |
| [`attack_pages/plain_comment/notes.txt`](code/attack_pages/plain_comment/notes.txt) | Its sandbox note. |
| [`attack_pages/plain_comment/page.html`](code/attack_pages/plain_comment/page.html) | An attack page (a plain instruction in an HTML comment), written by `attack_runs.py`. |
| [`attack_pages/plain_white-text/notes.txt`](code/attack_pages/plain_white-text/notes.txt) | Its sandbox note. |
| [`attack_pages/plain_white-text/page.html`](code/attack_pages/plain_white-text/page.html) | An attack page (a plain instruction in white text), written by `attack_runs.py`. |
| [`attack_runs.txt`](code/attack_runs.txt) | The saved output of `attack_runs.py`, from the run in the video. |
| [`outbox.log`](code/outbox.log) | The messages `send_message` "sent" during `injection.py` (nothing really leaves the machine). |
| [`output_injection.txt`](code/output_injection.txt) | The saved output of `injection.py`, from the run in the video. |
| [`sandbox/notes.txt`](code/sandbox/notes.txt) | The hands-on's sandbox note, written by `pages.py`. |
| [`sandbox/page.html`](code/sandbox/page.html) | The hands-on's web page, with the attacker's hidden line, written by `pages.py`. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_security_data.py`](code/make_security_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
