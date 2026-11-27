# Basic Socratic Tutor Chatbot (DAY 2)

A local Socratic tutor web chatbot powered by the Gemini Interactions API (`google-genai`) and Python's built-in HTTP server (zero extra web framework installs needed).

## Features

- **General Socratic Tutor**: Pick any topic/subject, skill level (`Beginner`, `Intermediate`, `Advanced`), and tutoring style (`Socratic`, `Explain + Mini-Quiz`, `Practice Coach`).
- **Multi-turn Context**: Uses Gemini Interactions API `previous_interaction_id` per session while re-applying updated `system_instruction` each turn.
- **Live Streaming UI**: Streams responses token-by-token over Server-Sent Events (SSE) to a clean local HTML/CSS/JS chat interface.
- **Quick Tutor Actions**: One-click buttons for *Give me a hint*, *Quiz me*, *Explain simpler*, and *Show an example*.

## Setup

1. Create a `.env` file in `DAY 2/` (copy from `.env.example`) and add your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_key_here
```

*(Alternatively, you can leave `.env` unset and paste your key directly in the Settings sidebar for that browser tab.)*

## Run

```bash
python3 server.py --open
```

Then visit `http://127.0.0.1:8000` in your browser (or use `--port 8080` to pick a different port).

## Tests

```bash
python3 -m unittest discover -s tests -v
```
