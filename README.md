# Contextomy Detector

Detect and analyze contextomies (quotes/clips taken out of context) in Community Notes datasets.

## Overview

This tool processes X/Twitter Community Notes to:

1. Filter notes that reference quotes/clips potentially taken out of context
2. Extract source content (transcripts, articles) from referenced URLs
3. Use GPT to identify contextomies in the source material
4. Match Community Notes to detected contextomies
5. Output a structured dataset for analysis

## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/contextomy_detector.git
cd contextomy_detector

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create a `.env` file with your API keys:

```bash
# Required
OPENAI_API_KEY=sk-...

# Optional (enable specific source extractors)
YOUTUBE_API_KEY=...           # YouTube Data API v3
GUARDIAN_API_KEY=...          # Guardian Open Platform
NYT_API_KEY=...               # NYT Article Search API
GOOGLE_FACTCHECK_API_KEY=...  # Google Fact Check Tools API
```

## Usage

### Basic Usage

```bash
python run_contextomy_analysis.py \
  --notes path/to/notes-00000.tsv \
  --ratings path/to/ratings-00005.tsv \
  --output my_analysis
```

### With Source Filtering

```bash
# Only process YouTube and Guardian URLs
python run_contextomy_analysis.py \
  --notes notes-00000.tsv \
  --ratings ratings-00005.tsv \
  --sources youtube,guardian \
  --output youtube_guardian_analysis
```

### With Row Limit (for testing)

```bash
# Process only first 10 matching notes
python run_contextomy_analysis.py \
  --notes notes-00000.tsv \
  --ratings ratings-00005.tsv \
  --limit 10 \
  --output test_run
```

### All Options

```bash
python run_contextomy_analysis.py \
  --notes PATH              # Path to Community Notes TSV (required)
  --ratings PATH            # Path to ratings TSV (required)
  --sources SOURCES         # Comma-separated: youtube,guardian,nyt,factcheck (default: all)
  --limit N                 # Process only first N matching notes (default: no limit)
  --output PREFIX           # Output file prefix (default: contextomy_analysis)
  --model MODEL             # OpenAI model (default: gpt-4.1-nano)
  --no-cache                # Disable caching (not recommended)
  --verbose                 # Print detailed progress
```

## Output

The tool generates three output files:

1. **`{output}_notes.tsv`** - One row per Community Note

   - Note text, tweet text, URL
   - Top extracted contextomy preview
   - Match results (does note identify a contextomy?)

2. **`{output}_contextomies.tsv`** - One row per detected contextomy

   - Cropped excerpt vs full context
   - Why it's misleading
   - Severity score

3. **`{output}.xlsx`** - Excel workbook with both sheets

## Supported Sources

| Source     | API Key Required           | What's Extracted                               |
| ---------- | -------------------------- | ---------------------------------------------- |
| YouTube    | `YOUTUBE_API_KEY`          | Video transcripts (via youtube-transcript-api) |
| Guardian   | `GUARDIAN_API_KEY`         | Article text                                   |
| NYT        | `NYT_API_KEY`              | Article headlines + abstracts                  |
| Fact Check | `GOOGLE_FACTCHECK_API_KEY` | Claim text + ratings                           |

## How It Works

1. **Filtering**: Notes are filtered to find those that:

   - Contain URLs to supported sources
   - Have "helpful" ratings indicating good sources + important context
   - Match contextomy-related text patterns

2. **Extraction**: Source content is fetched via APIs:

   - YouTube: Transcript via `youtube-transcript-api`
   - News: Article text via respective APIs
   - Results are cached to avoid repeated API calls

3. **Labeling**: GPT analyzes each transcript to identify potential contextomies:

   - Finds excerpts that could be misleadingly cropped
   - Provides the full context that changes interpretation
   - Ranks by severity

4. **Matching**: GPT compares each Community Note to detected contextomies:
   - Determines if the note is identifying a contextomy
   - Scores similarity between note's claim and detected contextomy
   - Explains what the note says vs what full context shows

## License

MIT
