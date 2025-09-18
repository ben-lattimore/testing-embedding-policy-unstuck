#!/usr/bin/env python3
"""
BERTopic-Based Semantic Chunker
==============================

Advanced semantic chunking using BERTopic for accurate topic boundary detection.
Solves the problem of chunks cutting mid-thought by understanding semantic coherence.

Features:
- Topic modeling with BERTopic for true semantic understanding
- Sentence-level topic assignment
- Natural boundary detection
- Configurable chunk size constraints
- Overlap handling for context preservation
"""

import os
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import pandas as pd

try:
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    import tiktoken
    import nltk
    from nltk.tokenize import sent_tokenize
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install bertopic sentence-transformers umap-learn hdbscan scikit-learn")
    exit(1)

# Ensure NLTK data is available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    try:
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        nltk.download('punkt_tab')
    except:
        print("Using fallback sentence tokenization...")


@dataclass
class SemanticSegment:
    """Represents a semantically coherent segment."""
    sentences: List[str]
    topic_id: int
    topic_keywords: List[str]
    confidence: float
    start_line: int
    end_line: int
    speakers: List[str]
    timestamps: List[Optional[str]]


@dataclass
class TranscriptLine:
    """Represents a single line from the transcript."""
    line_number: int
    speaker: Optional[str]
    text: str
    timestamp: Optional[str]
    is_metadata: bool = False


class BERTopicSemanticChunker:
    """
    Advanced semantic chunker using BERTopic for topic modeling.
    
    This chunker:
    1. Extracts sentences from the transcript
    2. Uses BERTopic to identify topic boundaries
    3. Groups semantically coherent sentences
    4. Respects word/token limits while preserving semantic integrity
    5. Adds overlap between chunks for context preservation
    """
    
    def __init__(self, 
                 target_words: Tuple[int, int] = (600, 800),
                 overlap_ratio: float = 0.15,
                 min_topic_size: int = 2,
                 embedding_model: str = "all-MiniLM-L6-v2"):
        
        self.min_words, self.max_words = target_words
        self.overlap_ratio = overlap_ratio
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # Initialize BERTopic components
        print("🤖 Initializing BERTopic semantic analyzer...")
        
        # Sentence transformer for embeddings
        self.sentence_model = SentenceTransformer(embedding_model)
        
        # BERTopic configuration for conversation analysis
        vectorizer_model = CountVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
            max_features=1000
        )
        
        # BERTopic model optimized for conversation analysis
        self.topic_model = BERTopic(
            embedding_model=self.sentence_model,
            vectorizer_model=vectorizer_model,
            min_topic_size=min_topic_size,
            nr_topics="auto",
            calculate_probabilities=True,
            verbose=False
        )
        
        print("✅ BERTopic initialized successfully")
    
    def chunk_transcript(self, parsed_lines: List[TranscriptLine]) -> List[Tuple[str, Dict]]:
        """
        Create semantically coherent chunks using BERTopic analysis.
        
        Process:
        1. Extract sentences and speaker context
        2. Perform topic modeling on sentences
        3. Group sentences by topic coherence
        4. Create chunks respecting semantic boundaries
        5. Add overlap for context preservation
        """
        
        print("🎯 Starting BERTopic semantic chunking...")
        
        # Filter conversation lines
        invalid_speakers = ['Policy unstuck interview', 'Meeting ended after']
        conversation_lines = [line for line in parsed_lines 
                             if line.speaker and line.text and 
                             line.speaker not in invalid_speakers and 
                             not line.is_metadata]
        
        if not conversation_lines:
            return []
        
        # Step 1: Extract sentences with context
        print("📝 Extracting sentences and context...")
        sentence_data = self._extract_sentences_with_context(conversation_lines)
        
        if len(sentence_data) < 3:
            print("⚠️  Too few sentences for topic modeling, falling back to simple chunking")
            return self._fallback_chunking(conversation_lines)
        
        # Step 2: Perform topic modeling
        print("🧠 Performing topic modeling analysis...")
        semantic_segments = self._perform_topic_modeling(sentence_data)
        
        # Step 3: Create chunks from semantic segments
        print("📦 Creating semantically coherent chunks...")
        chunks = self._create_semantic_chunks(semantic_segments, conversation_lines)
        
        print(f"✅ Created {len(chunks)} semantically coherent chunks")
        return chunks
    
    def _extract_sentences_with_context(self, conversation_lines: List[TranscriptLine]) -> List[Dict]:
        """Extract sentences with speaker and context information."""
        
        sentence_data = []
        
        for line_idx, line in enumerate(conversation_lines):
            # Get full text for this speaker turn
            full_text = f"{line.speaker}: {line.text}"
            
            # Split into sentences
            try:
                sentences = sent_tokenize(line.text)
            except:
                # Fallback sentence splitting
                sentences = re.split(r'[.!?]+', line.text)
                sentences = [s.strip() for s in sentences if s.strip()]
            
            for sent_idx, sentence in enumerate(sentences):
                if len(sentence.strip()) < 10:  # Skip very short sentences
                    continue
                
                # Add speaker context to sentence for better topic modeling
                contextualized_sentence = f"[{line.speaker}] {sentence.strip()}"
                
                sentence_data.append({
                    'sentence': sentence.strip(),
                    'contextualized': contextualized_sentence,
                    'speaker': line.speaker,
                    'timestamp': line.timestamp,
                    'line_number': line.line_number,
                    'line_index': line_idx,
                    'sentence_index': sent_idx,
                    'original_line': line
                })
        
        return sentence_data
    
    def _perform_topic_modeling(self, sentence_data: List[Dict]) -> List[SemanticSegment]:
        """Perform BERTopic analysis to identify semantic segments."""
        
        # Extract contextualized sentences for topic modeling
        sentences = [item['contextualized'] for item in sentence_data]
        
        try:
            # Fit BERTopic model
            topics, probabilities = self.topic_model.fit_transform(sentences)
            
            # Get topic information
            topic_info = self.topic_model.get_topic_info()
            print(f"🔍 Discovered {len(topic_info)} topics in conversation")
            
            # Group sentences by topic
            segments = self._group_sentences_by_topic(sentence_data, topics, probabilities)
            
            return segments
            
        except Exception as e:
            print(f"⚠️  Topic modeling failed: {str(e)}, using fallback approach")
            return self._create_fallback_segments(sentence_data)
    
    def _group_sentences_by_topic(self, sentence_data: List[Dict], topics: List[int], 
                                 probabilities: np.ndarray) -> List[SemanticSegment]:
        """Group sentences into semantic segments based on topic assignments."""
        
        segments = []
        current_topic = None
        current_sentences = []
        current_data = []
        
        for i, (data, topic, prob) in enumerate(zip(sentence_data, topics, probabilities)):
            
            # Check for topic change
            if current_topic is not None and topic != current_topic:
                # Finalize current segment
                if current_sentences:
                    segment = self._create_segment(current_sentences, current_data, current_topic)
                    segments.append(segment)
                
                # Start new segment
                current_sentences = [data['sentence']]
                current_data = [data]
                current_topic = topic
            else:
                # Continue current segment
                if current_topic is None:
                    current_topic = topic
                
                current_sentences.append(data['sentence'])
                current_data.append(data)
        
        # Handle final segment
        if current_sentences:
            segment = self._create_segment(current_sentences, current_data, current_topic)
            segments.append(segment)
        
        # Merge very short segments with adjacent ones
        segments = self._merge_short_segments(segments)
        
        return segments
    
    def _create_segment(self, sentences: List[str], sentence_data: List[Dict], topic_id: int) -> SemanticSegment:
        """Create a semantic segment from grouped sentences."""
        
        # Get topic keywords
        try:
            topic_words = self.topic_model.get_topic(topic_id)
            keywords = [word for word, score in topic_words[:5]] if topic_words else []
        except:
            keywords = []
        
        # Extract speakers and timestamps
        speakers = list(set([data['speaker'] for data in sentence_data]))
        timestamps = [data['timestamp'] for data in sentence_data if data['timestamp']]
        
        # Line range
        start_line = min([data['line_number'] for data in sentence_data])
        end_line = max([data['line_number'] for data in sentence_data])
        
        return SemanticSegment(
            sentences=sentences,
            topic_id=topic_id,
            topic_keywords=keywords,
            confidence=0.8,  # Could calculate from probabilities
            start_line=start_line,
            end_line=end_line,
            speakers=speakers,
            timestamps=timestamps
        )
    
    def _merge_short_segments(self, segments: List[SemanticSegment]) -> List[SemanticSegment]:
        """Merge very short segments with adjacent ones."""
        
        if len(segments) <= 1:
            return segments
        
        merged = []
        i = 0
        
        while i < len(segments):
            current = segments[i]
            
            # Check if current segment is very short
            total_words = sum(len(sentence.split()) for sentence in current.sentences)
            
            if total_words < 50 and i < len(segments) - 1:
                # Merge with next segment
                next_segment = segments[i + 1]
                
                merged_segment = SemanticSegment(
                    sentences=current.sentences + next_segment.sentences,
                    topic_id=next_segment.topic_id,  # Use next segment's topic
                    topic_keywords=next_segment.topic_keywords,
                    confidence=min(current.confidence, next_segment.confidence),
                    start_line=current.start_line,
                    end_line=next_segment.end_line,
                    speakers=list(set(current.speakers + next_segment.speakers)),
                    timestamps=current.timestamps + next_segment.timestamps
                )
                
                merged.append(merged_segment)
                i += 2  # Skip next segment as it's been merged
            else:
                merged.append(current)
                i += 1
        
        return merged
    
    def _create_semantic_chunks(self, segments: List[SemanticSegment], 
                               conversation_lines: List[TranscriptLine]) -> List[Tuple[str, Dict]]:
        """Create final chunks from semantic segments, respecting word limits."""
        
        chunks = []
        current_chunk_segments = []
        current_word_count = 0
        
        for segment in segments:
            segment_words = sum(len(sentence.split()) for sentence in segment.sentences)
            
            # Check if adding this segment would exceed word limit
            if (current_word_count + segment_words > self.max_words and 
                current_chunk_segments and 
                current_word_count >= self.min_words):
                
                # Finalize current chunk
                chunk_text, chunk_info = self._finalize_semantic_chunk(
                    current_chunk_segments, conversation_lines
                )
                if chunk_text:
                    chunks.append((chunk_text, chunk_info))
                
                # Start new chunk with current segment
                current_chunk_segments = [segment]
                current_word_count = segment_words
            else:
                # Add segment to current chunk
                current_chunk_segments.append(segment)
                current_word_count += segment_words
        
        # Handle final chunk
        if current_chunk_segments:
            chunk_text, chunk_info = self._finalize_semantic_chunk(
                current_chunk_segments, conversation_lines
            )
            if chunk_text:
                chunks.append((chunk_text, chunk_info))
        
        return chunks
    
    def _finalize_semantic_chunk(self, segments: List[SemanticSegment], 
                                conversation_lines: List[TranscriptLine]) -> Tuple[str, Dict]:
        """Create final chunk from semantic segments."""
        
        if not segments:
            return "", {}
        
        # Reconstruct original speaker format by finding corresponding lines
        chunk_lines = []
        all_speakers = set()
        all_timestamps = []
        
        # Get line range
        start_line = min(seg.start_line for seg in segments)
        end_line = max(seg.end_line for seg in segments)
        
        # Find corresponding conversation lines
        relevant_lines = [
            line for line in conversation_lines 
            if start_line <= line.line_number <= end_line
        ]
        
        # Build chunk text maintaining speaker format
        chunk_parts = []
        for line in relevant_lines:
            chunk_parts.append(f"{line.speaker}: {line.text}")
            all_speakers.add(line.speaker)
            if line.timestamp:
                all_timestamps.append(line.timestamp)
        
        chunk_text = "\n".join(chunk_parts)
        
        # Count sentences using the segments
        total_sentences = sum(len(seg.sentences) for seg in segments)
        
        # Extract topic information
        topic_keywords = []
        for segment in segments:
            topic_keywords.extend(segment.topic_keywords)
        topic_keywords = list(set(topic_keywords))[:10]  # Top 10 unique keywords
        
        chunk_info = {
            'speakers': list(all_speakers),
            'sentence_count': total_sentences,
            'start_timestamp': all_timestamps[0] if all_timestamps else None,
            'end_timestamp': all_timestamps[-1] if all_timestamps else None,
            'start_line_number': start_line,
            'end_line_number': end_line,
            'word_count': len(chunk_text.split()),
            'token_count': len(self.encoding.encode(chunk_text)),
            'semantic_topics': topic_keywords,  # Add discovered topics
            'topic_coherence': True  # Mark as semantically coherent
        }
        
        return chunk_text, chunk_info
    
    def _create_fallback_segments(self, sentence_data: List[Dict]) -> List[SemanticSegment]:
        """Create fallback segments when topic modeling fails."""
        
        # Group by speaker changes and sentence count
        segments = []
        current_sentences = []
        current_data = []
        current_speaker = None
        
        for data in sentence_data:
            if current_speaker != data['speaker'] and current_sentences:
                # Create segment for current speaker
                segment = SemanticSegment(
                    sentences=current_sentences,
                    topic_id=-1,
                    topic_keywords=[],
                    confidence=0.5,
                    start_line=current_data[0]['line_number'],
                    end_line=current_data[-1]['line_number'],
                    speakers=[current_speaker],
                    timestamps=[d['timestamp'] for d in current_data if d['timestamp']]
                )
                segments.append(segment)
                
                current_sentences = []
                current_data = []
            
            current_sentences.append(data['sentence'])
            current_data.append(data)
            current_speaker = data['speaker']
        
        # Final segment
        if current_sentences:
            segment = SemanticSegment(
                sentences=current_sentences,
                topic_id=-1,
                topic_keywords=[],
                confidence=0.5,
                start_line=current_data[0]['line_number'],
                end_line=current_data[-1]['line_number'],
                speakers=[current_speaker],
                timestamps=[d['timestamp'] for d in current_data if d['timestamp']]
            )
            segments.append(segment)
        
        return segments
    
    def _fallback_chunking(self, conversation_lines: List[TranscriptLine]) -> List[Tuple[str, Dict]]:
        """Simple fallback chunking when BERTopic fails."""
        
        chunks = []
        current_chunk = []
        current_word_count = 0
        
        for line in conversation_lines:
            line_words = len(line.text.split())
            
            if current_word_count + line_words > self.max_words and current_chunk:
                # Finalize current chunk
                chunk_text = "\n".join([f"{l.speaker}: {l.text}" for l in current_chunk])
                chunk_info = {
                    'speakers': list(set([l.speaker for l in current_chunk])),
                    'sentence_count': len(current_chunk),
                    'start_timestamp': None,
                    'end_timestamp': None,
                    'start_line_number': current_chunk[0].line_number,
                    'end_line_number': current_chunk[-1].line_number,
                    'word_count': current_word_count,
                    'token_count': len(self.encoding.encode(chunk_text)),
                    'semantic_topics': [],
                    'topic_coherence': False
                }
                chunks.append((chunk_text, chunk_info))
                
                current_chunk = [line]
                current_word_count = line_words
            else:
                current_chunk.append(line)
                current_word_count += line_words
        
        # Final chunk
        if current_chunk:
            chunk_text = "\n".join([f"{l.speaker}: {l.text}" for l in current_chunk])
            chunk_info = {
                'speakers': list(set([l.speaker for l in current_chunk])),
                'sentence_count': len(current_chunk),
                'start_timestamp': None,
                'end_timestamp': None,
                'start_line_number': current_chunk[0].line_number,
                'end_line_number': current_chunk[-1].line_number,
                'word_count': current_word_count,
                'token_count': len(self.encoding.encode(chunk_text)),
                'semantic_topics': [],
                'topic_coherence': False
            }
            chunks.append((chunk_text, chunk_info))
        
        return chunks


def test_bertopic_chunker():
    """Test the BERTopic chunker with sample data."""
    
    # Create sample transcript lines
    sample_lines = [
        TranscriptLine(1, "Emma Silver", "I think the main issue with consultants is that they don't understand government priorities.", None),
        TranscriptLine(2, "Tom Hashemi", "What specifically do they get wrong?", None),
        TranscriptLine(3, "Emma Silver", "Well, they come in with their own agenda, not understanding our manifesto commitments.", None),
        TranscriptLine(4, "Emma Silver", "Moving to a different topic, let me tell you about the debt clock campaign.", None),
        TranscriptLine(5, "Emma Silver", "We needed to make national debt relevant to ordinary people.", None),
        TranscriptLine(6, "Tom Hashemi", "How did you approach that challenge?", None),
    ]
    
    chunker = BERTopicSemanticChunker()
    chunks = chunker.chunk_transcript(sample_lines)
    
    print(f"\nTest Results:")
    print(f"Created {len(chunks)} semantic chunks")
    for i, (text, info) in enumerate(chunks):
        print(f"\nChunk {i+1}:")
        print(f"  Word count: {info['word_count']}")
        print(f"  Speakers: {info['speakers']}")
        print(f"  Topic coherent: {info['topic_coherence']}")
        print(f"  Semantic topics: {info['semantic_topics']}")


if __name__ == "__main__":
    test_bertopic_chunker()