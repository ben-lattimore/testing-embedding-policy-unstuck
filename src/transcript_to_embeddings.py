#!/usr/bin/env python3
"""
Transcript to Embeddings Converter
==================================

This script converts interview transcripts into OpenAI embeddings with rich metadata
for storage in a Pinecone vector database. It intelligently chunks transcripts based
on semantic boundaries while preserving context and speaker information.

Usage:
    python transcript_to_embeddings.py

Requirements:
    - openai
    - tiktoken
    - Python 3.8+
"""

import os
import re
import json
import hashlib
import getpass
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import time

try:
    import openai
    import tiktoken
    from dotenv import load_dotenv
except ImportError:
    print("Missing required packages. Please install:")
    print("pip install openai tiktoken python-dotenv")
    exit(1)


@dataclass
class TranscriptLine:
    """Represents a single line from the transcript."""
    line_number: int
    speaker: Optional[str]
    text: str
    timestamp: Optional[str]
    is_metadata: bool = False


@dataclass
class ChunkMetadata:
    """Comprehensive metadata for each chunk."""
    # Essential for Search & Filtering
    chunk_id: str
    interview_type: str
    participant_count: int
    topic_tags: List[str]
    chunk_word_count: int
    chunk_token_count: int
    
    # Useful for Context & Retrieval
    chunk_sequence: int
    primary_speaker: Optional[str]
    contains_question: bool
    contains_answer: bool
    emotion_tone: str
    
    # Technical
    processing_date: str
    embedding_model: str
    file_hash: str
    
    # Source Information
    source_file: str
    start_timestamp: Optional[str]
    end_timestamp: Optional[str]
    speakers_in_chunk: List[str]
    start_line_number: int
    end_line_number: int
    
    # For Pinecone
    total_chunks: int


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding and metadata."""
    text: str
    metadata: ChunkMetadata
    embedding: List[float]


class TranscriptParser:
    """Parses transcript files and extracts structured data."""
    
    def __init__(self):
        # Updated patterns for actual transcript format (no line number prefixes)
        self.speaker_pattern = re.compile(r'^([A-Za-z ]+): (.+)$')
        self.timestamp_pattern = re.compile(r'^(\d{2}:\d{2}:\d{2})$')
        self.metadata_patterns = {
            'title': re.compile(r'^(.+?)\s*–\s*Transcript.*', re.IGNORECASE),
            'attendees': re.compile(r'^Attendees$', re.IGNORECASE),
            'transcript_start': re.compile(r'^Transcript$', re.IGNORECASE)
        }
    
    def parse_file(self, file_path: str) -> Tuple[Dict[str, str], List[TranscriptLine]]:
        """Parse transcript file and return metadata and structured lines."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Transcript file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        file_metadata = {
            'source_file': os.path.basename(file_path),
            'file_hash': self._calculate_file_hash(file_path),
            'title': '',
            'attendees': []
        }
        
        parsed_lines = []
        current_timestamp = None
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
                
            line_data = self._parse_line(line, line_num)
            if line_data:
                # Update current timestamp if we find one
                if line_data.timestamp:
                    current_timestamp = line_data.timestamp
                elif current_timestamp and not line_data.timestamp:
                    line_data.timestamp = current_timestamp
                
                # Extract file-level metadata
                if line_data.line_number <= 5:  # Header area
                    self._extract_file_metadata(line, file_metadata)
                
                parsed_lines.append(line_data)
        
        return file_metadata, parsed_lines
    
    def _parse_line(self, line: str, line_number: int) -> Optional[TranscriptLine]:
        """Parse a single line from the transcript."""
        # Try speaker pattern first
        speaker_match = self.speaker_pattern.match(line)
        if speaker_match:
            speaker, text = speaker_match.groups()
            return TranscriptLine(
                line_number=line_number,
                speaker=speaker.strip(),
                text=text.strip(),
                timestamp=None
            )
        
        # Try timestamp pattern
        timestamp_match = self.timestamp_pattern.match(line)
        if timestamp_match:
            timestamp = timestamp_match.group(1)
            return TranscriptLine(
                line_number=line_number,
                speaker=None,
                text="",
                timestamp=timestamp,
                is_metadata=True
            )
        
        # General metadata line
        return TranscriptLine(
            line_number=line_number,
            speaker=None,
            text=line.strip(),
            timestamp=None,
            is_metadata=True
        )
    
    def _extract_file_metadata(self, line: str, metadata: Dict[str, str]):
        """Extract metadata from header lines."""
        title_match = self.metadata_patterns['title'].match(line)
        if title_match:
            metadata['title'] = title_match.group(1)
        elif 'Attendees' in line:
            # Next line should contain attendee names
            pass
        elif any(name in line for name in ['Emma Silver', 'Tom Hashemi']) and 'Attendees' not in line:
            # Extract attendee names
            names = re.findall(r'([A-Z][a-z]+ [A-Z][a-z]+)', line)
            metadata['attendees'].extend(names)
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA256 hash of the file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()


class SemanticChunker:
    """Intelligently chunks transcript based on semantic boundaries."""
    
    def __init__(self, min_tokens: int = 500, max_tokens: int = 1500, 
                 overlap_words: Tuple[int, int] = (100, 150)):
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.min_overlap_words, self.max_overlap_words = overlap_words
        self.encoding = tiktoken.get_encoding("cl100k_base")  # GPT-4 encoding
    
    def chunk_transcript(self, parsed_lines: List[TranscriptLine]) -> List[Tuple[str, Dict]]:
        """Create semantic chunks from parsed transcript lines."""
        chunks = []
        current_chunk = []
        current_token_count = 0
        
        # Filter out metadata lines and focus on actual conversation
        # Also filter out lines that shouldn't be treated as speaker lines
        invalid_speakers = ['Policy unstuck interview', 'Meeting ended after']
        conversation_lines = [line for line in parsed_lines 
                             if line.speaker and line.text and 
                             line.speaker not in invalid_speakers and 
                             not line.is_metadata]
        
        i = 0
        while i < len(conversation_lines):
            line = conversation_lines[i]
            line_text = f"{line.speaker}: {line.text}"
            line_tokens = len(self.encoding.encode(line_text))
            
            # Check if adding this line would exceed max tokens
            if current_token_count + line_tokens > self.max_tokens and current_chunk:
                # Create chunk from current content
                chunk_text, chunk_info = self._finalize_chunk(current_chunk)
                if chunk_text:  # Only add non-empty chunks
                    chunks.append((chunk_text, chunk_info))
                
                # Start new chunk with improved overlap
                overlap_lines = self._get_improved_overlap_lines(current_chunk)
                current_chunk = overlap_lines + [line]
                current_token_count = sum(len(self.encoding.encode(f"{ol.speaker}: {ol.text}")) 
                                        for ol in overlap_lines) + line_tokens
            else:
                current_chunk.append(line)
                current_token_count += line_tokens
            
            # Check for topic boundary (significant speaker change or long pause)
            if self._is_topic_boundary(conversation_lines, i) and current_token_count >= self.min_tokens:
                chunk_text, chunk_info = self._finalize_chunk(current_chunk)
                if chunk_text:
                    chunks.append((chunk_text, chunk_info))
                current_chunk = []
                current_token_count = 0
            
            i += 1
        
        # Handle remaining content
        if current_chunk:
            chunk_text, chunk_info = self._finalize_chunk(current_chunk)
            if chunk_text:
                chunks.append((chunk_text, chunk_info))
        
        return chunks
    
    def _is_topic_boundary(self, lines: List[TranscriptLine], index: int) -> bool:
        """Detect potential topic boundaries."""
        if index >= len(lines) - 1:
            return False
        
        current_line = lines[index]
        next_line = lines[index + 1]
        
        # Topic shift indicators
        topic_keywords = [
            'changing', 'moving', 'shifting', 'next', 'different', 'other',
            'question', 'ask', 'talk about', 'discuss', 'regarding'
        ]
        
        current_text = current_line.text.lower()
        return any(keyword in current_text for keyword in topic_keywords)
    
    def _get_improved_overlap_lines(self, chunk: List[TranscriptLine]) -> List[TranscriptLine]:
        """Get improved overlap lines for context preservation."""
        if not chunk:
            return []
        
        target_overlap_words = self.min_overlap_words
        max_overlap_words = self.max_overlap_words
        
        overlap_lines = []
        word_count = 0
        
        # Work backwards from the end of the chunk
        for line in reversed(chunk):
            line_words = len(line.text.split())
            potential_count = word_count + line_words
            
            if potential_count <= max_overlap_words:
                overlap_lines.insert(0, line)
                word_count = potential_count
                
                # Stop if we have enough words and this is a natural boundary
                if (word_count >= target_overlap_words and 
                    self._is_sentence_boundary(line)):
                    break
            else:
                # Include this line anyway if we haven't reached minimum
                if word_count < target_overlap_words:
                    overlap_lines.insert(0, line)
                    word_count = potential_count
                break
        
        return overlap_lines
    
    def _is_sentence_boundary(self, line: TranscriptLine) -> bool:
        """Check if line ends at a sentence boundary."""
        text = line.text.strip()
        return text.endswith('.') or text.endswith('!') or text.endswith('?') or text.endswith('"')
    
    def _finalize_chunk(self, lines: List[TranscriptLine]) -> Tuple[str, Dict]:
        """Convert lines into a final chunk with metadata."""
        if not lines:
            return "", {}
        
        # Build chunk text
        chunk_text = "\n".join([f"{line.speaker}: {line.text}" for line in lines])
        
        # Extract chunk information
        speakers = list(set([line.speaker for line in lines if line.speaker]))
        timestamps = [line.timestamp for line in lines if line.timestamp]
        
        chunk_info = {
            'speakers': speakers,
            'start_timestamp': timestamps[0] if timestamps else None,
            'end_timestamp': timestamps[-1] if timestamps else None,
            'start_line_number': lines[0].line_number,
            'end_line_number': lines[-1].line_number,
            'word_count': len(chunk_text.split()),
            'token_count': len(self.encoding.encode(chunk_text))
        }
        
        return chunk_text, chunk_info


class MetadataExtractor:
    """Extracts comprehensive metadata from chunks."""
    
    def __init__(self):
        self.question_indicators = ['?', 'what', 'how', 'why', 'when', 'where', 'who', 'which']
        self.emotion_keywords = {
            'positive': ['good', 'great', 'excellent', 'fantastic', 'love', 'amazing', 'wonderful'],
            'negative': ['difficult', 'problem', 'issue', 'challenging', 'hard', 'tough', 'struggle'],
            'neutral': ['okay', 'fine', 'alright', 'standard', 'normal', 'regular']
        }
    
    def extract_metadata(self, chunk_text: str, chunk_info: Dict, file_metadata: Dict, 
                        chunk_sequence: int, total_chunks: int) -> ChunkMetadata:
        """Extract comprehensive metadata from a chunk."""
        
        # Generate unique chunk ID
        chunk_id = f"{file_metadata['source_file']}_{chunk_sequence:03d}"
        
        # Extract topics (simple keyword extraction - could be enhanced with NLP)
        topic_tags = self._extract_topics(chunk_text)
        
        # Determine primary speaker
        primary_speaker = self._get_primary_speaker(chunk_text, chunk_info['speakers'])
        
        # Analyze content
        contains_question = self._contains_question(chunk_text)
        contains_answer = self._contains_answer(chunk_text)
        emotion_tone = self._analyze_emotion(chunk_text)
        
        return ChunkMetadata(
            # Essential for Search & Filtering
            chunk_id=chunk_id,
            interview_type="policy_interview",  # Could be auto-detected
            participant_count=len(chunk_info['speakers']),
            topic_tags=topic_tags,
            chunk_word_count=chunk_info['word_count'],
            chunk_token_count=chunk_info['token_count'],
            
            # Useful for Context & Retrieval
            chunk_sequence=chunk_sequence,
            primary_speaker=primary_speaker,
            contains_question=contains_question,
            contains_answer=contains_answer,
            emotion_tone=emotion_tone,
            
            # Technical
            processing_date=datetime.now().isoformat(),
            embedding_model="text-embedding-3-large",
            file_hash=file_metadata['file_hash'],
            
            # Source Information
            source_file=file_metadata['source_file'],
            start_timestamp=chunk_info['start_timestamp'],
            end_timestamp=chunk_info['end_timestamp'],
            speakers_in_chunk=chunk_info['speakers'],
            start_line_number=chunk_info['start_line_number'],
            end_line_number=chunk_info['end_line_number'],
            total_chunks=total_chunks
        )
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extract key topics from chunk text."""
        # Simple keyword-based topic extraction
        policy_topics = [
            'government', 'policy', 'politics', 'legislation', 'parliament',
            'transport', 'environment', 'budget', 'treasury', 'heathrow',
            'railway', 'scooter', 'consultation', 'manifesto', 'election'
        ]
        
        text_lower = text.lower()
        found_topics = [topic for topic in policy_topics if topic in text_lower]
        
        # Add general topics based on content analysis
        if '?' in text:
            found_topics.append('question')
        if any(word in text_lower for word in ['advice', 'recommendation', 'suggest']):
            found_topics.append('advice')
        if any(word in text_lower for word in ['experience', 'learned', 'lesson']):
            found_topics.append('experience')
        
        return list(set(found_topics))[:5]  # Limit to top 5 topics
    
    def _get_primary_speaker(self, chunk_text: str, speakers: List[str]) -> Optional[str]:
        """Determine the primary speaker in the chunk."""
        if not speakers:
            return None
        if len(speakers) == 1:
            return speakers[0]
        
        # Count words per speaker
        speaker_word_counts = {}
        for speaker in speakers:
            pattern = f"{speaker}:(.+?)(?={speakers[0]}:|{speakers[1] if len(speakers) > 1 else ''}:|$)"
            matches = re.findall(pattern, chunk_text, re.DOTALL)
            word_count = sum(len(match.split()) for match in matches)
            speaker_word_counts[speaker] = word_count
        
        return max(speaker_word_counts, key=speaker_word_counts.get) if speaker_word_counts else speakers[0]
    
    def _contains_question(self, text: str) -> bool:
        """Check if chunk contains questions."""
        return '?' in text or any(indicator in text.lower() for indicator in self.question_indicators)
    
    def _contains_answer(self, text: str) -> bool:
        """Check if chunk contains answers (heuristic-based)."""
        # Look for answer patterns
        answer_patterns = ['yes,', 'no,', 'i think', 'i believe', 'in my opinion', 'actually', 'well,']
        text_lower = text.lower()
        return any(pattern in text_lower for pattern in answer_patterns)
    
    def _analyze_emotion(self, text: str) -> str:
        """Analyze emotional tone of the chunk."""
        text_lower = text.lower()
        
        emotion_scores = {}
        for emotion, keywords in self.emotion_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            emotion_scores[emotion] = score
        
        if not any(emotion_scores.values()):
            return 'neutral'
        
        return max(emotion_scores, key=emotion_scores.get)


class EmbeddingGenerator:
    """Generates OpenAI embeddings for text chunks."""
    
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = "text-embedding-3-large"
        self.batch_size = 10
    
    def generate_embeddings(self, chunks_with_metadata: List[Tuple[str, ChunkMetadata]]) -> List[EmbeddedChunk]:
        """Generate embeddings for all chunks with retry logic."""
        embedded_chunks = []
        
        print(f"Generating embeddings for {len(chunks_with_metadata)} chunks...")
        
        for i, (chunk_text, metadata) in enumerate(chunks_with_metadata):
            try:
                print(f"Processing chunk {i+1}/{len(chunks_with_metadata)}")
                
                response = self.client.embeddings.create(
                    input=chunk_text,
                    model=self.model
                )
                
                embedding = response.data[0].embedding
                embedded_chunks.append(EmbeddedChunk(
                    text=chunk_text,
                    metadata=metadata,
                    embedding=embedding
                ))
                
                # Rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                print(f"Error generating embedding for chunk {i+1}: {str(e)}")
                continue
        
        return embedded_chunks


class OutputFormatter:
    """Formats output for review and storage."""
    
    def create_markdown_report(self, embedded_chunks: List[EmbeddedChunk], file_metadata: Dict) -> str:
        """Create a markdown report of the processed chunks."""
        
        report = [
            "# Transcript Embedding Report",
            "",
            f"**Source File:** {file_metadata['source_file']}",
            f"**File Hash:** {file_metadata['file_hash']}",
            f"**Total Chunks:** {len(embedded_chunks)}",
            f"**Processing Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Embedding Model:** text-embedding-3-large (3072 dimensions)",
            "",
            "## Summary Statistics",
            "",
            f"- Total word count: {sum(chunk.metadata.chunk_word_count for chunk in embedded_chunks):,}",
            f"- Total token count: {sum(chunk.metadata.chunk_token_count for chunk in embedded_chunks):,}",
            f"- Average chunk size: {sum(chunk.metadata.chunk_token_count for chunk in embedded_chunks) // len(embedded_chunks)} tokens",
            f"- Participants: {len(set().union(*[chunk.metadata.speakers_in_chunk for chunk in embedded_chunks]))}",
            "",
            "---",
            ""
        ]
        
        for i, chunk in enumerate(embedded_chunks):
            report.extend([
                f"## Chunk {i+1}: {chunk.metadata.chunk_id}",
                "",
                "### Metadata",
                "",
                f"| Field | Value |",
                f"|-------|-------|",
                f"| Chunk ID | {chunk.metadata.chunk_id} |",
                f"| Sequence | {chunk.metadata.chunk_sequence}/{chunk.metadata.total_chunks} |",
                f"| Speakers | {', '.join(chunk.metadata.speakers_in_chunk)} |",
                f"| Primary Speaker | {chunk.metadata.primary_speaker or 'None'} |",
                f"| Word Count | {chunk.metadata.chunk_word_count} |",
                f"| Token Count | {chunk.metadata.chunk_token_count} |",
                f"| Timestamps | {chunk.metadata.start_timestamp} - {chunk.metadata.end_timestamp} |",
                f"| Contains Question | {chunk.metadata.contains_question} |",
                f"| Contains Answer | {chunk.metadata.contains_answer} |",
                f"| Emotion Tone | {chunk.metadata.emotion_tone} |",
                f"| Topic Tags | {', '.join(chunk.metadata.topic_tags)} |",
                f"| Line Range | {chunk.metadata.start_line_number}-{chunk.metadata.end_line_number} |",
                "",
                "### Content",
                "",
                "```",
                chunk.text,
                "```",
                "",
                f"*Embedding: 3072-dimensional vector generated with {chunk.metadata.embedding_model}*",
                "",
                "---",
                ""
            ])
        
        return "\n".join(report)
    
    def save_embeddings_json(self, embedded_chunks: List[EmbeddedChunk], output_path: str):
        """Save embeddings and metadata in JSON format for Pinecone upload."""
        data = []
        
        for chunk in embedded_chunks:
            data.append({
                'id': chunk.metadata.chunk_id,
                'values': chunk.embedding,
                'metadata': {k: v for k, v in asdict(chunk.metadata).items() if k != 'embedding_vector'}
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    """Main execution function."""
    print("=== Transcript to Embeddings Converter ===\n")
    
    # Load environment variables
    load_dotenv()
    
    # Get API key from environment or prompt
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or api_key == 'your_openai_api_key_here':
        print("OpenAI API key not found in .env file.")
        api_key = getpass.getpass("Enter your OpenAI API key: ")
        if not api_key:
            print("API key is required!")
            return
    
    # AI cleaning configuration
    enable_ai_cleaning = os.getenv('ENABLE_AI_CLEANING', 'false').lower() == 'true'
    cleaning_level = os.getenv('CLEANING_LEVEL', 'moderate')
    preserve_hesitations = os.getenv('PRESERVE_HESITATIONS', 'true').lower() == 'true'
    preserve_interruptions = os.getenv('PRESERVE_INTERRUPTIONS', 'true').lower() == 'true'
    
    # File paths
    input_file = "TEXT.md"
    output_markdown = "embedding_report.md"
    output_json = "embeddings_for_pinecone.json"
    
    try:
        # Initialize components
        parser = TranscriptParser()
        chunker = SemanticChunker()
        metadata_extractor = MetadataExtractor()
        embedding_generator = EmbeddingGenerator(api_key)
        formatter = OutputFormatter()
        
        print("1. Parsing transcript file...")
        file_metadata, parsed_lines = parser.parse_file(input_file)
        print(f"   Parsed {len(parsed_lines)} lines")
        
        # Optional AI cleaning step
        if enable_ai_cleaning:
            try:
                from transcript_cleaner import TranscriptCleaner, CleaningConfig, CleaningLevel
                
                print("\n2. AI cleaning transcript...")
                
                # Configure cleaning
                level_map = {
                    'light': CleaningLevel.LIGHT,
                    'moderate': CleaningLevel.MODERATE,
                    'aggressive': CleaningLevel.AGGRESSIVE
                }
                
                config = CleaningConfig(
                    level=level_map.get(cleaning_level, CleaningLevel.MODERATE),
                    preserve_hesitations=preserve_hesitations,
                    preserve_interruptions=preserve_interruptions
                )
                
                cleaner = TranscriptCleaner(api_key, config)
                
                # Extract conversation lines for cleaning
                conversation_lines = [f"{line.speaker}: {line.text}" for line in parsed_lines 
                                    if line.speaker and line.text and not line.is_metadata]
                
                if conversation_lines:
                    cleaned_lines, cleaning_stats = cleaner.clean_transcript_lines(conversation_lines)
                    
                    # Re-parse cleaned lines back into TranscriptLine objects
                    cleaned_parsed_lines = []
                    for i, cleaned_line in enumerate(cleaned_lines):
                        if ': ' in cleaned_line:
                            speaker, text = cleaned_line.split(': ', 1)
                            cleaned_parsed_lines.append(TranscriptLine(
                                line_number=i+1,
                                speaker=speaker.strip(),
                                text=text.strip(),
                                timestamp=None
                            ))
                    
                    # Use cleaned lines for chunking
                    parsed_lines = cleaned_parsed_lines
                    print(f"   Cleaned {len(conversation_lines)} → {len(cleaned_lines)} lines")
                    print(f"   Improvements: {cleaning_stats['fillers_removed']} fillers removed, {cleaning_stats['fragments_merged']} fragments merged")
                else:
                    print("   No conversation lines found to clean")
                    
            except ImportError:
                print("   ⚠️  transcript_cleaner module not found, skipping AI cleaning")
            except Exception as e:
                print(f"   ⚠️  AI cleaning failed: {str(e)}, continuing with original transcript")
        
        step_num = 3 if enable_ai_cleaning else 2
        print(f"\n{step_num}. Creating semantic chunks...")
        chunks = chunker.chunk_transcript(parsed_lines)
        print(f"   Created {len(chunks)} chunks")
        
        step_num += 1
        print(f"\n{step_num}. Extracting metadata...")
        chunks_with_metadata = []
        for i, (chunk_text, chunk_info) in enumerate(chunks):
            metadata = metadata_extractor.extract_metadata(
                chunk_text, chunk_info, file_metadata, i+1, len(chunks)
            )
            chunks_with_metadata.append((chunk_text, metadata))
        
        step_num += 1
        print(f"\n{step_num}. Generating embeddings...")
        embedded_chunks = embedding_generator.generate_embeddings(chunks_with_metadata)
        print(f"   Generated embeddings for {len(embedded_chunks)} chunks")
        
        step_num += 1
        print(f"\n{step_num}. Creating output files...")
        
        # Create markdown report
        markdown_report = formatter.create_markdown_report(embedded_chunks, file_metadata)
        with open(output_markdown, 'w', encoding='utf-8') as f:
            f.write(markdown_report)
        print(f"   Markdown report saved to: {output_markdown}")
        
        # Save JSON for Pinecone
        formatter.save_embeddings_json(embedded_chunks, output_json)
        print(f"   Pinecone-ready JSON saved to: {output_json}")
        
        print(f"\n✅ Processing complete!")
        print(f"   Total chunks: {len(embedded_chunks)}")
        print(f"   Total tokens: {sum(chunk.metadata.chunk_token_count for chunk in embedded_chunks):,}")
        print(f"   Review the markdown file: {output_markdown}")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return


if __name__ == "__main__":
    main()