#!/usr/bin/env python3
"""
Cross-Reference Detection for Transcript Chunks
===============================================

Prototype implementation for detecting when speakers reference earlier parts
of the conversation using pattern matching and semantic analysis.

Usage:
    from src.utils.reference_detector import ReferenceDetector
    
    detector = ReferenceDetector()
    references = detector.detect_all_references(chunks_with_metadata)
"""

import re
import time
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from datetime import datetime
import logging

try:
    import spacy
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
except ImportError as e:
    print(f"Missing optional packages for reference detection: {e}")
    print("Install with: pip install spacy scikit-learn")


@dataclass
class Reference:
    """Represents a detected cross-reference between chunks."""
    source_chunk_id: str
    target_chunk_id: str
    confidence: float
    reference_type: str  # "explicit", "topic", "speaker", "temporal" 
    context: str  # The phrase that triggered the reference
    match_details: Dict[str, Any]


class ReferenceDetector:
    """
    Detects cross-references between chunks in conversational transcripts.
    
    Supports multiple detection strategies:
    - Explicit references: "as I mentioned", "going back to"
    - Topic references: "about the transport policy", "the Heathrow issue"  
    - Speaker references: "like Emma said", "Tom mentioned"
    - Temporal references: "earlier", "at the beginning"
    """
    
    def __init__(self, enable_semantic_matching: bool = True):
        """Initialize the reference detector.
        
        Args:
            enable_semantic_matching: Whether to use TF-IDF for semantic similarity
        """
        self.enable_semantic_matching = enable_semantic_matching
        self.logger = logging.getLogger(__name__)
        
        # Initialize NLP components if available
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            self.nlp = None
            self.logger.warning("spaCy model not available, using pattern matching only")
        
        # Reference patterns organized by type
        self.reference_patterns = {
            "explicit": [
                # Direct callbacks to earlier statements
                r'\b(?:as I (?:mentioned|said|told you)(?:\s+(?:earlier|before))?)\b',
                r'\b(?:like I (?:mentioned|said|told you)(?:\s+(?:earlier|before))?)\b',
                r'\b(?:going back to|returning to)\b',
                r'\b(?:back to (?:what|the point|my point))\b',
                r'\b(?:as (?:we|I) discussed)\b',
                r'\b(?:like (?:we|I) (?:talked about|discussed))\b',
                r'\b(?:to go back to)\b',
                r'\b(?:coming back to)\b',
            ],
            
            "speaker": [
                # References to what other speakers said
                r'\b(?:as (?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*) (?:mentioned|said|told us))\b',
                r'\b(?:like (?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*) (?:mentioned|said|told us))\b',
                r'\b(?:(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*) (?:mentioned|said) (?:that|earlier))\b',
                r'\b(?:building on what (?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*) said)\b',
            ],
            
            "temporal": [
                # Time-based references
                r'\b(?:earlier (?:in our conversation|today|we (?:talked|discussed)))\b',
                r'\b(?:at the (?:beginning|start)(?:\s+we)?)\b', 
                r'\b(?:before (?:we|I) (?:talked about|mentioned))\b',
                r'\b(?:(?:a few minutes|moments) ago)\b',
                r'\b(?:previously (?:we|I) (?:discussed|mentioned))\b',
            ],
            
            "topic": [
                # Topic-specific callbacks
                r'\b(?:(?:about|regarding) the .{1,50}(?:we discussed|I mentioned))\b',
                r'\b(?:the .{1,30}(?:issue|topic|point|policy|problem) (?:we|I))\b',
                r'\b(?:that .{1,20}(?:we talked about|I mentioned))\b',
            ]
        }
        
        # Compile all patterns
        self.compiled_patterns = {}
        for ref_type, patterns in self.reference_patterns.items():
            self.compiled_patterns[ref_type] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
    
    def build_chunk_index(self, chunks_with_metadata: List[Tuple[str, Any]]) -> Dict[str, Any]:
        """
        Build an index of chunks for efficient reference matching.
        
        Args:
            chunks_with_metadata: List of (text, metadata) tuples
            
        Returns:
            Index containing speaker statements, topics, and semantic vectors
        """
        index = {
            "chunks": {},  # chunk_id -> {text, metadata, topics, speakers}
            "speakers": {},  # speaker -> [chunk_ids]
            "topics": {},  # topic -> [chunk_ids]  
            "timeline": [],  # [(chunk_id, sequence)]
        }
        
        # Extract key information from each chunk
        for chunk_text, metadata in chunks_with_metadata:
            chunk_id = metadata.chunk_id
            
            # Store chunk data
            chunk_data = {
                "text": chunk_text,
                "metadata": metadata,
                "speakers": metadata.speakers_in_chunk,
                "topics": self._extract_key_topics(chunk_text, metadata),
                "sequence": metadata.chunk_sequence,
            }
            
            index["chunks"][chunk_id] = chunk_data
            index["timeline"].append((chunk_id, metadata.chunk_sequence))
            
            # Index by speakers
            for speaker in metadata.speakers_in_chunk:
                if speaker not in index["speakers"]:
                    index["speakers"][speaker] = []
                index["speakers"][speaker].append(chunk_id)
            
            # Index by topics
            for topic in chunk_data["topics"]:
                if topic not in index["topics"]:
                    index["topics"][topic] = []
                index["topics"][topic].append(chunk_id)
        
        # Sort timeline by sequence
        index["timeline"].sort(key=lambda x: x[1])
        
        # Build semantic similarity index if enabled
        if self.enable_semantic_matching and len(chunks_with_metadata) > 1:
            try:
                chunk_texts = [text for text, _ in chunks_with_metadata]
                chunk_ids = [metadata.chunk_id for _, metadata in chunks_with_metadata]
                
                vectorizer = TfidfVectorizer(
                    max_features=1000,
                    stop_words='english',
                    ngram_range=(1, 2)
                )
                
                tfidf_matrix = vectorizer.fit_transform(chunk_texts)
                
                index["semantic"] = {
                    "vectorizer": vectorizer,
                    "tfidf_matrix": tfidf_matrix,
                    "chunk_ids": chunk_ids
                }
                
                self.logger.info(f"Built semantic index with {len(chunk_ids)} chunks")
                
            except Exception as e:
                self.logger.warning(f"Failed to build semantic index: {e}")
                index["semantic"] = None
        else:
            index["semantic"] = None
            
        return index
    
    def _extract_key_topics(self, text: str, metadata: Any) -> List[str]:
        """Extract key topics from chunk text and metadata."""
        topics = []
        
        # From metadata topic hierarchy
        if hasattr(metadata, 'topic_hierarchy'):
            for main_topic, sub_topics in metadata.topic_hierarchy.items():
                topics.append(main_topic)
                topics.extend(sub_topics)
        
        # From generic topics
        if hasattr(metadata, 'generic_topics'):
            topics.extend(metadata.generic_topics)
        
        # From action tags
        if hasattr(metadata, 'action_tags'):
            topics.extend(metadata.action_tags)
        
        # Extract prominent entities/subjects from text
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ["ORG", "GPE", "EVENT", "LAW"]:
                    topics.append(ent.text.lower())
        
        return list(set(topics))  # Remove duplicates
    
    def detect_references(self, chunk_text: str, metadata: Any, index: Dict[str, Any]) -> List[Reference]:
        """
        Detect references in a single chunk.
        
        Args:
            chunk_text: Text content of the chunk
            metadata: Chunk metadata
            index: Pre-built chunk index
            
        Returns:
            List of detected references
        """
        references = []
        source_chunk_id = metadata.chunk_id
        
        # Only look for references in chunks that aren't the first
        if metadata.chunk_sequence <= 1:
            return references
        
        # Get earlier chunks for reference matching
        earlier_chunks = [
            (chunk_id, seq) for chunk_id, seq in index["timeline"] 
            if seq < metadata.chunk_sequence
        ]
        
        # 1. Explicit reference detection
        explicit_refs = self._detect_explicit_references(
            chunk_text, source_chunk_id, earlier_chunks, index
        )
        references.extend(explicit_refs)
        
        # 2. Speaker reference detection  
        speaker_refs = self._detect_speaker_references(
            chunk_text, source_chunk_id, earlier_chunks, index, metadata.speakers_in_chunk
        )
        references.extend(speaker_refs)
        
        # 3. Topic reference detection
        topic_refs = self._detect_topic_references(
            chunk_text, source_chunk_id, earlier_chunks, index
        )
        references.extend(topic_refs)
        
        # 4. Temporal reference detection
        temporal_refs = self._detect_temporal_references(
            chunk_text, source_chunk_id, earlier_chunks, index
        )
        references.extend(temporal_refs)
        
        return references
    
    def _detect_explicit_references(
        self, text: str, source_id: str, earlier_chunks: List[Tuple[str, int]], index: Dict
    ) -> List[Reference]:
        """Detect explicit reference phrases."""
        references = []
        
        for pattern in self.compiled_patterns["explicit"]:
            matches = pattern.finditer(text)
            
            for match in matches:
                context = match.group(0)
                
                # Find the most likely target chunk using semantic similarity
                target_chunk_id = self._find_best_semantic_match(
                    text, source_id, earlier_chunks, index
                )
                
                if target_chunk_id:
                    references.append(Reference(
                        source_chunk_id=source_id,
                        target_chunk_id=target_chunk_id,
                        confidence=0.8,  # High confidence for explicit references
                        reference_type="explicit",
                        context=context,
                        match_details={
                            "pattern": pattern.pattern,
                            "start": match.start(),
                            "end": match.end()
                        }
                    ))
        
        return references
    
    def _detect_speaker_references(
        self, text: str, source_id: str, earlier_chunks: List[Tuple[str, int]], 
        index: Dict, current_speakers: List[str]
    ) -> List[Reference]:
        """Detect references to what other speakers said."""
        references = []
        
        for pattern in self.compiled_patterns["speaker"]:
            matches = pattern.finditer(text)
            
            for match in matches:
                context = match.group(0)
                
                # Extract speaker name from the match
                speaker_names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', context)
                
                for speaker_name in speaker_names:
                    if speaker_name in index["speakers"] and speaker_name not in current_speakers:
                        # Find the most recent chunk where this speaker spoke
                        speaker_chunks = index["speakers"][speaker_name]
                        recent_chunk = self._find_most_recent_chunk(
                            speaker_chunks, earlier_chunks
                        )
                        
                        if recent_chunk:
                            references.append(Reference(
                                source_chunk_id=source_id,
                                target_chunk_id=recent_chunk,
                                confidence=0.75,
                                reference_type="speaker", 
                                context=context,
                                match_details={
                                    "speaker": speaker_name,
                                    "pattern": pattern.pattern
                                }
                            ))
        
        return references
    
    def _detect_topic_references(
        self, text: str, source_id: str, earlier_chunks: List[Tuple[str, int]], index: Dict
    ) -> List[Reference]:
        """Detect references to previously discussed topics."""
        references = []
        
        # Extract topics mentioned in current chunk
        current_topics = self._extract_key_topics(text, type('obj', (object,), {
            'topic_hierarchy': {},
            'generic_topics': [],
            'action_tags': []
        })())
        
        # Look for topic references in earlier chunks
        for topic in current_topics:
            if topic in index["topics"]:
                topic_chunks = index["topics"][topic]
                
                # Find earlier chunks that discussed this topic
                earlier_topic_chunks = [
                    chunk_id for chunk_id in topic_chunks
                    if any(chunk_id == ec_id for ec_id, seq in earlier_chunks)
                ]
                
                if earlier_topic_chunks:
                    # Use the most recent one
                    target_chunk = self._find_most_recent_chunk(
                        earlier_topic_chunks, earlier_chunks  
                    )
                    
                    if target_chunk:
                        references.append(Reference(
                            source_chunk_id=source_id,
                            target_chunk_id=target_chunk,
                            confidence=0.6,  # Medium confidence for topic matches
                            reference_type="topic",
                            context=f"Topic: {topic}",
                            match_details={
                                "topic": topic,
                                "topic_chunks": len(earlier_topic_chunks)
                            }
                        ))
        
        return references
    
    def _detect_temporal_references(
        self, text: str, source_id: str, earlier_chunks: List[Tuple[str, int]], index: Dict
    ) -> List[Reference]:
        """Detect temporal references like 'earlier' or 'at the beginning'."""
        references = []
        
        for pattern in self.compiled_patterns["temporal"]:
            matches = pattern.finditer(text)
            
            for match in matches:
                context = match.group(0)
                
                # Temporal references often point to early chunks
                if "beginning" in context.lower() or "start" in context.lower():
                    # Point to first chunk
                    if earlier_chunks:
                        target_chunk = earlier_chunks[0][0] 
                else:
                    # Point to a recent earlier chunk
                    target_chunk = self._find_best_semantic_match(
                        text, source_id, earlier_chunks, index
                    )
                
                if target_chunk:
                    references.append(Reference(
                        source_chunk_id=source_id,
                        target_chunk_id=target_chunk,
                        confidence=0.65,
                        reference_type="temporal",
                        context=context,
                        match_details={
                            "pattern": pattern.pattern,
                            "temporal_type": "beginning" if "beginning" in context.lower() else "recent"
                        }
                    ))
        
        return references
    
    def _find_best_semantic_match(
        self, text: str, source_id: str, earlier_chunks: List[Tuple[str, int]], index: Dict
    ) -> Optional[str]:
        """Find the most semantically similar earlier chunk."""
        if not index.get("semantic") or len(earlier_chunks) == 0:
            # Fallback: return the most recent earlier chunk
            if earlier_chunks:
                return earlier_chunks[-1][0]
            return None
        
        try:
            semantic_index = index["semantic"]
            vectorizer = semantic_index["vectorizer"]
            tfidf_matrix = semantic_index["tfidf_matrix"]
            chunk_ids = semantic_index["chunk_ids"]
            
            # Transform current text
            current_vector = vectorizer.transform([text])
            
            # Get indices of earlier chunks
            earlier_indices = []
            for chunk_id, _ in earlier_chunks:
                try:
                    idx = chunk_ids.index(chunk_id)
                    earlier_indices.append(idx)
                except ValueError:
                    continue
            
            if not earlier_indices:
                return None
            
            # Calculate similarities
            similarities = cosine_similarity(
                current_vector, 
                tfidf_matrix[earlier_indices]
            )[0]
            
            # Find the best match
            if len(similarities) > 0:
                best_idx = np.argmax(similarities)
                best_similarity = similarities[best_idx]
                
                # Only return if similarity is above threshold
                if best_similarity > 0.1:
                    return chunk_ids[earlier_indices[best_idx]]
            
        except Exception as e:
            self.logger.warning(f"Semantic matching failed: {e}")
        
        # Fallback to most recent
        if earlier_chunks:
            return earlier_chunks[-1][0]
        return None
    
    def _find_most_recent_chunk(
        self, candidate_chunks: List[str], earlier_chunks: List[Tuple[str, int]]
    ) -> Optional[str]:
        """Find the most recent chunk from candidates."""
        earlier_chunk_map = {chunk_id: seq for chunk_id, seq in earlier_chunks}
        
        valid_candidates = [
            (chunk_id, earlier_chunk_map[chunk_id])
            for chunk_id in candidate_chunks
            if chunk_id in earlier_chunk_map
        ]
        
        if valid_candidates:
            # Return the one with highest sequence number
            return max(valid_candidates, key=lambda x: x[1])[0]
        
        return None
    
    def detect_all_references(
        self, chunks_with_metadata: List[Tuple[str, Any]]
    ) -> Dict[str, List[Reference]]:
        """
        Detect references across all chunks.
        
        Args:
            chunks_with_metadata: List of (text, metadata) tuples
            
        Returns:
            Dictionary mapping chunk_id to list of references
        """
        start_time = time.time()
        
        # Build index
        self.logger.info("Building chunk index for reference detection...")
        index = self.build_chunk_index(chunks_with_metadata)
        
        # Detect references for each chunk
        all_references = {}
        
        for chunk_text, metadata in chunks_with_metadata:
            chunk_id = metadata.chunk_id
            references = self.detect_references(chunk_text, metadata, index)
            
            if references:
                all_references[chunk_id] = references
                self.logger.debug(f"Found {len(references)} references in {chunk_id}")
        
        end_time = time.time()
        total_references = sum(len(refs) for refs in all_references.values())
        
        self.logger.info(
            f"Reference detection completed in {end_time - start_time:.2f}s. "
            f"Found {total_references} references across {len(chunks_with_metadata)} chunks."
        )
        
        return all_references
    
    def format_references_for_metadata(self, references: List[Reference]) -> List[Dict[str, Any]]:
        """
        Format references for inclusion in chunk metadata.
        
        Args:
            references: List of Reference objects
            
        Returns:
            List of reference dictionaries for JSON serialization
        """
        return [
            {
                "chunk_id": ref.target_chunk_id,
                "confidence": ref.confidence,
                "reference_type": ref.reference_type,
                "context": ref.context,
                "match_details": ref.match_details
            }
            for ref in references
        ]


def demo_reference_detection():
    """Demo function showing reference detection on sample text."""
    
    # Sample chunks for testing
    from types import SimpleNamespace
    
    sample_chunks = [
        ("Emma Silver: First of all, I just got to Thank you for inviting me to do this. We'll be talking about government policy and transport issues.", 
         SimpleNamespace(chunk_id="TEXT_001", chunk_sequence=1, speakers_in_chunk=["Emma Silver"], 
                        topic_hierarchy={"government": ["policy", "transport"]}, generic_topics=[], action_tags=[])),
        
        ("Tom Hashemi: What prompted the move into nonprofit world? Emma Silver: As I mentioned earlier, I'd always worked with nonprofits in some capacity.", 
         SimpleNamespace(chunk_id="TEXT_002", chunk_sequence=2, speakers_in_chunk=["Tom Hashemi", "Emma Silver"],
                        topic_hierarchy={"nonprofit": ["organizations"]}, generic_topics=[], action_tags=[])),
        
        ("Emma Silver: Going back to what we discussed about transport policy, the Heathrow issue was huge. Like I said before, these priorities can shift dramatically.", 
         SimpleNamespace(chunk_id="TEXT_003", chunk_sequence=3, speakers_in_chunk=["Emma Silver"],
                        topic_hierarchy={"transport": ["policy", "heathrow"]}, generic_topics=[], action_tags=[])),
    ]
    
    detector = ReferenceDetector(enable_semantic_matching=True)
    all_references = detector.detect_all_references(sample_chunks)
    
    print("=== Reference Detection Demo ===")
    for chunk_id, references in all_references.items():
        print(f"\nChunk {chunk_id}:")
        for ref in references:
            print(f"  -> References {ref.target_chunk_id} ({ref.reference_type})")
            print(f"     Context: {ref.context}")
            print(f"     Confidence: {ref.confidence:.2f}")


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Run demo
    demo_reference_detection()