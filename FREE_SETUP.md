# AIHawk, free edition

This fork of [AIHawk](https://github.com/feder-cr/Jobs_Applier_AI_Agent) runs on **Google Gemini's free tier** instead of
OrcaRouter, so it costs nothing to use. Everything else is upstream AIHawk: the job database, the search, the Firefox that
fills and sends the forms, and the record of each application.

## What changed from upstream

| | Upstream | This fork |
|---|---|---|
| AI service | OrcaRouter only (paid, about $5 to start) | Any OpenAI-compatible service. Gemini's free tier by default |
| Job scoring | Jev, a private OrcaRouter model | Any chat model, 10 postings per request, 2 requests at a time. Jev is still used if you point it at OrcaRouter |
| Key | `ORCAROUTER_API_KEY` | `AIHAWK_API_KEY`, `GEMINI_API_KEY` or `ORCAROUTER_API_KEY`, or typed in |
| Usage statistics (PostHog) | Always on | Off. Set `AIHAWK_TELEMETRY=1` to send them |
| Cost shown per application | Priced | "unknown" (free tiers publish no prices) |

## 1. Get a free Gemini key

Go to <https://aistudio.google.com/apikey>, sign in with a Google account and press **Create API key**. No card is needed.
Copy the key, which starts with `AIza`.

The free tier has per-minute and per-day limits. If AIHawk says the service is limiting the key, wait a minute. If it keeps
happening, today's quota is used up and you can try again tomorrow. Google may use free-tier prompts to improve its products,
and those prompts include your CV and your answers. If that is a problem for you, use a paid key or a local model (see step 5).

## 2. Install

You need [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`, or on Windows
`powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`) and git.

```bash
git clone <your fork's URL> aihawk
cd aihawk
git checkout free-gemini
uv tool install --python 3.12 .
```

To update later: `git pull && uv tool install --reinstall --python 3.12 .`

Applying needs **Linux with a desktop, or Windows**. On a Mac AIHawk can find and score jobs but cannot send applications,
because its browser has no Mac build. The first application downloads that browser (about 430 MB).

## 3. Give it the key

Linux:

```bash
export GEMINI_API_KEY="AIza..."   # add this line to ~/.bashrc to keep it
```

Windows (PowerShell):

```powershell
setx GEMINI_API_KEY "AIza..."     # then open a new terminal
```

If you skip this step, AIHawk asks for the key on its first screen and keeps it in `~/.aihawk/key`.

## 4. Try it without sending anything

```bash
AIHAWK_DRY_RUN=1 aihawk ~/path/to/resume.pdf          # Linux
```

```powershell
$env:AIHAWK_DRY_RUN=1; aihawk C:\path\to\resume.pdf   # Windows
```

In a dry run each form is filled and then left unsent, and a screenshot is saved. Check a few of these before you let it send
anything. When they look right, run `aihawk` without the variable.

Keys: arrows to move, space to select, **a** to apply to what you selected, **s** for what was sent, **e** for settings
(including "Your answers": the phone number, links and other facts forms ask for), **q** to quit.

## 5. A free backup: Mistral (optional)

When all four Gemini models AIHawk uses are out of today's free quota, AIHawk hands the calls to Mistral by itself, if it has
a Mistral key. Make a key on Mistral's free "Experiment" plan at <https://console.mistral.ai/api-keys>, then:

```powershell
setx MISTRAL_API_KEY "your_mistral_key"   # then open a new terminal
```

Nothing else changes: Gemini is still asked first, and Mistral only when Gemini is out of quota.

## 6. Other free or local services (optional)

Put these in `~/.aihawk/aihawk.yaml`, or set `AIHAWK_BASE_URL` and `AIHAWK_API_KEY`:

```yaml
# Groq, free tier (https://console.groq.com/keys)
base_url: https://api.groq.com/openai/v1
model: meta-llama/llama-4-scout-17b-16e-instruct
quick_model: meta-llama/llama-4-scout-17b-16e-instruct
decision_model: meta-llama/llama-4-scout-17b-16e-instruct
```

```yaml
# Ollama on your own computer: free and private, but small models fill forms badly
base_url: http://localhost:11434/v1
model: qwen2.5vl:32b
quick_model: qwen2.5vl:32b
decision_model: qwen2.5vl:32b
```

The forms model must support tool calls and images. Model names on free tiers change often, so check the provider's list.

## Read this before you send applications

- **Check the dry runs.** The AI fills forms in your name. A free model can get a field wrong, and you cannot take back an
  application once it is sent.
- **Apply where you would actually take the job.** Sending to everything mostly fills recruiters' inboxes, and some
  companies flag candidates who apply to many roles at once.
- **Workday and similar sites** get an account created with your email and a password AIHawk generates. You can see that
  password under Settings → Your answers.
