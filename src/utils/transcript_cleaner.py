#!/usr/bin/env python3
"""
AI Transcript Cleaner
====================

This module uses OpenAI to clean and improve transcript quality before embedding.
It can fix transcription errors, standardize speaker names, remove excessive filler
words, and merge fragmented sentences while preserving authenticity.

Features:
- Configurable cleaning levels (light, moderate, aggressive)
- Preserve speaker authenticity vs clean for embedding optimization
- Batch processing for cost efficiency
- Rollback capability (keeps original)
"""

import re
import json
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import openai
import time


class CleaningLevel(Enum):
    """Different levels of transcript cleaning."""
    LIGHT = "light"        # Minimal: fix obvious errors, standardize names
    MODERATE = "moderate"  # Balanced: + remove excessive fillers, fix fragments  
    AGGRESSIVE = "aggressive"  # Heavy: + restructure for clarity


@dataclass
class CleaningConfig:
    """Configuration for transcript cleaning."""
    level: CleaningLevel = CleaningLevel.MODERATE
    preserve_hesitations: bool = True  # Keep some "um", "uh" for authenticity
    preserve_interruptions: bool = True  # Keep conversation dynamics
    standardize_speakers: bool = True  # "Emma Silver" instead of "Emma"
    fix_fragments: bool = True  # Merge incomplete sentences
    remove_transcription_artifacts: bool = True  # [inaudible], timestamps, etc.
    batch_size: int = 5  # Lines to process in one API call


class TranscriptCleaner:
    """AI-powered transcript cleaner."""
    
    def __init__(self, api_key: str, config: CleaningConfig = None):
        self.client = openai.OpenAI(api_key=api_key)
        self.config = config or CleaningConfig()
        self.speaker_mapping = {}  # Track standardized speaker names
    
    def clean_transcript_lines(self, lines: List[str]) -> Tuple[List[str], Dict[str, any]]:
        """
        Clean a list of transcript lines using AI.
        Returns: (cleaned_lines, cleaning_report)
        """
        if not lines:
            return lines, {"status": "no_lines_to_clean"}
        
        print(f"🧹 AI Cleaning: {len(lines)} lines with {self.config.level.value} level...")
        
        cleaned_lines = []
        cleaning_stats = {
            "original_lines": len(lines),
            "speaker_standardizations": {},
            "fragments_merged": 0,
            "fillers_removed": 0,
            "errors_fixed": 0,
            "api_calls": 0
        }
        
        # Process in batches for efficiency
        for i in range(0, len(lines), self.config.batch_size):
            batch = lines[i:i + self.config.batch_size]
            
            try:
                cleaned_batch, batch_stats = self._clean_batch(batch)
                cleaned_lines.extend(cleaned_batch)
                
                # Merge statistics
                for key in ["fragments_merged", "fillers_removed", "errors_fixed"]:
                    cleaning_stats[key] += batch_stats.get(key, 0)
                
                cleaning_stats["speaker_standardizations"].update(
                    batch_stats.get("speaker_standardizations", {})
                )
                cleaning_stats["api_calls"] += 1
                
                # Rate limiting
                time.sleep(0.5)
                
            except Exception as e:
                print(f"⚠️  Error cleaning batch {i//self.config.batch_size + 1}: {str(e)}")
                # Fallback: use original lines
                cleaned_lines.extend(batch)
        
        cleaning_stats["cleaned_lines"] = len(cleaned_lines)
        print(f"✅ Cleaning complete: {cleaning_stats['api_calls']} API calls")
        
        return cleaned_lines, cleaning_stats
    
    def _clean_batch(self, batch: List[str]) -> Tuple[List[str], Dict]:
        """Clean a batch of lines using OpenAI."""
        
        # Prepare the cleaning prompt
        prompt = self._build_cleaning_prompt(batch)
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",  # Cost-effective for text processing
            messages=[
                {"role": "system", "content": self._get_system_prompt()},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,  # Low temperature for consistent cleaning
            max_tokens=2000
        )
        
        cleaned_text = response.choices[0].message.content.strip()
        
        # Parse the response back into lines
        cleaned_lines = [line.strip() for line in cleaned_text.split('\n') if line.strip()]
        
        # Generate basic statistics (could be enhanced with more detailed parsing)
        batch_stats = {
            "fragments_merged": max(0, len(batch) - len(cleaned_lines)),
            "fillers_removed": self._count_filler_reductions(batch, cleaned_lines),
            "errors_fixed": 0,  # Would need more sophisticated detection
            "speaker_standardizations": self._detect_speaker_changes(batch, cleaned_lines)
        }
        
        return cleaned_lines, batch_stats
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt based on cleaning configuration."""
        
        base_prompt = """You are an expert transcript cleaner. Your job is to improve transcript quality while preserving the authentic voice and meaning of speakers."""
        
        instructions = []
        
        if self.config.level == CleaningLevel.LIGHT:
            instructions.extend([
                "- Fix obvious transcription errors (misheard words, typos)",
                "- Standardize speaker names consistently",
                "- Keep all speech patterns, hesitations, and interruptions",
                "- Make minimal changes"
            ])
        
        elif self.config.level == CleaningLevel.MODERATE:
            instructions.extend([
                "- Fix transcription errors and typos",
                "- Standardize speaker names",
                "- Remove excessive filler words (but keep some for authenticity)",
                "- Merge sentence fragments that clearly belong together",
                "- Preserve speaking style and personality"
            ])
        
        elif self.config.level == CleaningLevel.AGGRESSIVE:
            instructions.extend([
                "- Fix all transcription errors",
                "- Standardize speaker names and formatting",
                "- Remove most filler words and repetition",
                "- Restructure fragmented sentences into complete thoughts",
                "- Improve clarity while preserving meaning",
                "- Keep important hesitations that indicate uncertainty"
            ])
        
        if self.config.preserve_hesitations:
            instructions.append("- Keep meaningful hesitations (um, uh) that indicate uncertainty or thinking")
        
        if self.config.preserve_interruptions:
            instructions.append("- Preserve conversation dynamics (interruptions, overlapping speech)")
        
        if self.config.remove_transcription_artifacts:
            instructions.append("- Remove transcription artifacts: [inaudible], [crosstalk], timestamps, etc.")
        
        return f"{base_prompt}\n\nInstructions:\n" + "\n".join(instructions) + "\n\nReturn only the cleaned transcript lines, one per line."
    
    def _build_cleaning_prompt(self, batch: List[str]) -> str:
        """Build the cleaning prompt for a batch of lines."""
        
        lines_text = "\n".join([f"{i+1}. {line}" for i, line in enumerate(batch)])
        
        return f"""Please clean the following transcript lines according to the instructions:

{lines_text}

Return the cleaned version with the same structure (one line per speaker statement)."""
    
    def _count_filler_reductions(self, original: List[str], cleaned: List[str]) -> int:
        """Estimate how many filler words were removed."""
        
        filler_words = ['um', 'uh', 'er', 'ah', 'like', 'you know', 'I mean']
        
        original_count = sum(
            len(re.findall(r'\b(?:' + '|'.join(filler_words) + r')\b', line.lower()))
            for line in original
        )
        
        cleaned_count = sum(
            len(re.findall(r'\b(?:' + '|'.join(filler_words) + r')\b', line.lower()))
            for line in cleaned
        )
        
        return max(0, original_count - cleaned_count)
    
    def _detect_speaker_changes(self, original: List[str], cleaned: List[str]) -> Dict[str, str]:
        """Detect speaker name standardizations."""
        
        # This is a simplified implementation
        # In practice, you'd want more sophisticated speaker name detection
        standardizations = {}
        
        for orig, clean in zip(original, cleaned):
            orig_speakers = re.findall(r'^([^:]+):', orig)
            clean_speakers = re.findall(r'^([^:]+):', clean)
            
            if orig_speakers and clean_speakers:
                orig_speaker = orig_speakers[0].strip()
                clean_speaker = clean_speakers[0].strip()
                
                if orig_speaker != clean_speaker:
                    standardizations[orig_speaker] = clean_speaker
        
        return standardizations


def create_cleaning_report(original_lines: List[str], cleaned_lines: List[str], 
                         stats: Dict, config: CleaningConfig) -> str:
    """Create a detailed cleaning report."""
    
    report = [
        "# AI Transcript Cleaning Report",
        "",
        f"**Cleaning Level:** {config.level.value}",
        f"**Original Lines:** {stats['original_lines']}",
        f"**Cleaned Lines:** {stats['cleaned_lines']}",
        f"**Lines Merged:** {stats['original_lines'] - stats['cleaned_lines']}",
        f"**API Calls:** {stats['api_calls']}",
        "",
        "## Improvements Made",
        f"- 🔀 Fragments merged: {stats['fragments_merged']}",
        f"- 🧹 Filler words reduced: {stats['fillers_removed']}",
        f"- 🔧 Errors fixed: {stats['errors_fixed']}",
        "",
        "## Speaker Standardizations",
    ]
    
    if stats['speaker_standardizations']:
        for original, standardized in stats['speaker_standardizations'].items():
            report.append(f"- `{original}` → `{standardized}`")
    else:
        report.append("- No speaker name changes")
    
    report.extend([
        "",
        "## Sample Comparisons",
        "",
        "### Before (Original)",
        "```"
    ])
    
    # Show first 5 lines as sample
    for i, line in enumerate(original_lines[:5]):
        report.append(f"{i+1}. {line}")
    
    report.extend([
        "```",
        "",
        "### After (Cleaned)",
        "```"
    ])
    
    for i, line in enumerate(cleaned_lines[:5]):
        report.append(f"{i+1}. {line}")
    
    report.extend([
        "```",
        "",
        "---",
        "*Use the cleaned version for better embeddings, or stick with the original to preserve complete authenticity.*"
    ])
    
    return "\n".join(report)


# Integration example
def integrate_with_main_pipeline():
    """Example of how to integrate cleaning into the main pipeline."""
    
    example_code = '''
# In your main script, add this optional step:

if ENABLE_AI_CLEANING:
    from transcript_cleaner import TranscriptCleaner, CleaningConfig, CleaningLevel
    
    cleaner = TranscriptCleaner(api_key, CleaningConfig(
        level=CleaningLevel.MODERATE,
        preserve_hesitations=True,
        preserve_interruptions=True
    ))
    
    # Extract raw text lines from parsed transcript
    raw_lines = [f"{line.speaker}: {line.text}" for line in parsed_lines 
                 if line.speaker and line.text]
    
    # Clean the lines
    cleaned_lines, cleaning_stats = cleaner.clean_transcript_lines(raw_lines)
    
    # Re-parse the cleaned lines back into TranscriptLine objects
    cleaned_parsed_lines = []
    for i, cleaned_line in enumerate(cleaned_lines):
        if ': ' in cleaned_line:
            speaker, text = cleaned_line.split(': ', 1)
            cleaned_parsed_lines.append(TranscriptLine(
                line_number=i+1,
                speaker=speaker,
                text=text,
                timestamp=None
            ))
    
    # Use cleaned_parsed_lines instead of parsed_lines for chunking
    chunks = chunker.chunk_transcript(cleaned_parsed_lines)
'''
    
    return example_code


if __name__ == "__main__":
    # Quick test
    print("AI Transcript Cleaner Module")
    print("This module integrates with the main transcript processor")
    print("to provide optional AI-powered cleaning before embedding.")
    print("\nConfiguration options:")
    print("- Light: Minimal cleaning, preserve authenticity")  
    print("- Moderate: Balanced improvement vs preservation")
    print("- Aggressive: Maximum clarity for embeddings")