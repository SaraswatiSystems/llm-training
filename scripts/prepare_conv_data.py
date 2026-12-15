"""
prepare_conv_data.py — Process raw dialogue datasets into clean conversational training data.

Combines:
  - DailyDialog (ParlAI JSON) — clean daily conversations
  - MovieCorpus (plain text) — movie script dialogues
  - TwitterLowerAsciiCorpus (plain text) — multi-turn twitter conversations

Output format (alternating turns with markers):
  User: Hello, how are you?
  Bot: I'm doing well, thanks!
  User: What are you up to?
  Bot: Just chatting with you.
  <END>

Usage:
  python3 scripts/prepare_conv_data.py
  python3 scripts/prepare_conv_data.py --max_mb 20
"""

import argparse
import json
import os
import re
import sys


def clean_text(text):
    """Clean a single utterance."""
    text = text.strip()
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing quotes
    text = text.strip('"\'')
    # Skip if too short or garbage
    if len(text) < 2:
        return None
    # Skip if mostly non-ascii
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio < 0.8:
        return None
    return text


def process_dailydialog(path):
    """Process DailyDialog JSONL file into conversations."""
    conversations = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            turns = []
            for turn in entry.get('dialogue', []):
                text = clean_text(turn.get('text', ''))
                if text:
                    turns.append(text)

            if len(turns) >= 2:
                conversations.append(turns)

    return conversations


def process_movie_corpus(path, max_convs=50000):
    """
    Process MovieCorpus.txt — lines alternate between speakers.
    Group consecutive lines into conversations (split when there's
    a long gap or topic shift heuristic).
    """
    conversations = []
    current = []

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            text = clean_text(line)
            if text is None:
                # Blank/bad line = conversation boundary
                if len(current) >= 2:
                    conversations.append(current)
                    if len(conversations) >= max_convs:
                        break
                current = []
                continue

            current.append(text)

            # Cap individual conversations at 10 turns
            if len(current) >= 10:
                conversations.append(current)
                if len(conversations) >= max_convs:
                    break
                current = []

    if len(current) >= 2:
        conversations.append(current)

    return conversations


def process_twitter_corpus(path):
    """
    Process TwitterLowerAsciiCorpus.txt — conversations separated by 3 blank lines.
    """
    conversations = []
    current = []

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        blank_count = 0
        for line in f:
            stripped = line.strip()
            if not stripped:
                blank_count += 1
                if blank_count >= 3 and len(current) >= 2:
                    conversations.append(current)
                    current = []
                continue

            blank_count = 0
            text = clean_text(stripped)
            if text:
                current.append(text)

    if len(current) >= 2:
        conversations.append(current)

    return conversations


def format_conversation(turns):
    """Format a list of turns into User/Bot alternating format."""
    lines = []
    for i, turn in enumerate(turns):
        speaker = "User" if i % 2 == 0 else "Bot"
        lines.append(f"{speaker}: {turn}")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description="Prepare conversational training data")
    parser.add_argument("--data_dir", type=str, default="data/conv",
                        help="Directory with raw datasets")
    parser.add_argument("--output", type=str, default="data/conv_train.txt",
                        help="Output file path")
    parser.add_argument("--max_mb", type=float, default=0,
                        help="Max output size in MB (0 = unlimited)")
    parser.add_argument("--movie_max", type=int, default=30000,
                        help="Max movie conversations to include")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, args.data_dir)
    output_path = os.path.join(base, args.output)

    print("=" * 60)
    print("  Prepare Conversational Training Data")
    print("=" * 60)

    all_conversations = []

    # 1. DailyDialog (highest quality)
    dd_paths = [
        os.path.join(data_dir, "dailydialog_raw", "train.json"),
        os.path.join(data_dir, "dailydialog_raw", "valid.json"),
        os.path.join(data_dir, "dailydialog_raw", "test.json"),
    ]
    for dd_path in dd_paths:
        if os.path.exists(dd_path):
            convs = process_dailydialog(dd_path)
            print(f"\n  DailyDialog ({os.path.basename(dd_path)}): {len(convs)} conversations")
            all_conversations.extend(convs)

    # 2. Movie Corpus
    movie_path = os.path.join(data_dir, "MovieCorpus.txt")
    if os.path.exists(movie_path):
        convs = process_movie_corpus(movie_path, max_convs=args.movie_max)
        print(f"  MovieCorpus: {len(convs)} conversations")
        all_conversations.extend(convs)

    # 3. Twitter Corpus
    twitter_path = os.path.join(data_dir, "TwitterLowerAsciiCorpus.txt")
    if os.path.exists(twitter_path):
        convs = process_twitter_corpus(twitter_path)
        print(f"  TwitterCorpus: {len(convs)} conversations")
        all_conversations.extend(convs)

    print(f"\n  Total conversations: {len(all_conversations)}")

    # Stats
    total_turns = sum(len(c) for c in all_conversations)
    avg_turns = total_turns / max(len(all_conversations), 1)
    print(f"  Total turns: {total_turns}")
    print(f"  Avg turns/conversation: {avg_turns:.1f}")

    # Write output
    print(f"\n  Writing to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    max_bytes = int(args.max_mb * 1024 * 1024) if args.max_mb > 0 else float('inf')
    written_bytes = 0
    written_convs = 0

    with open(output_path, 'w', encoding='utf-8') as f:
        for conv in all_conversations:
            formatted = format_conversation(conv) + '\n<END>\n'
            encoded = formatted.encode('utf-8')
            if written_bytes + len(encoded) > max_bytes:
                break
            f.write(formatted)
            written_bytes += len(encoded)
            written_convs += 1

    size_mb = written_bytes / 1024 / 1024
    print(f"  Written: {written_convs} conversations, {size_mb:.1f} MB")

    # Show sample
    print(f"\n  Sample conversations:")
    for i, conv in enumerate(all_conversations[:3]):
        print(f"\n  --- Conversation {i+1} ---")
        print(f"  {format_conversation(conv)}")

    print(f"\n{'=' * 60}")
    print(f"  Data ready: {output_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
