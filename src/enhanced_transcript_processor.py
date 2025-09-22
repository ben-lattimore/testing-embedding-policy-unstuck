#!/usr/bin/env python3
"""
Enhanced Transcript to Embeddings Converter
===========================================

Improved version with:
- Consistent semantic chunking (600-800 words with 15% overlap)
- Named Entity Recognition (NER) 
- Hierarchical topic taxonomy
- Blog-specific content classification
- Better sentence boundary detection
"""

import os
import re
import json
import hashlib
import getpass
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, asdict
import time

try:
    import openai
    import tiktoken
    from dotenv import load_dotenv
    import spacy
    import nltk
    from nltk.tokenize import sent_tokenize
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install openai tiktoken python-dotenv spacy nltk")
    print("Then run: python -m spacy download en_core_web_sm")
    print("And: python -c \"import nltk; nltk.download('punkt')\"")
    exit(1)

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Please install the English spaCy model:")
    print("python -m spacy download en_core_web_sm")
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
class EnhancedChunkMetadata:
    """Enhanced metadata with NER and blog-specific fields."""
    # Core identification
    chunk_id: str
    chunk_sequence: int
    total_chunks: int
    
    # Content metrics
    chunk_word_count: int
    chunk_token_count: int
    sentence_count: int
    
    # Speaker analysis
    speakers_in_chunk: List[str]
    primary_speaker: Optional[str]
    participant_count: int
    
    # Enhanced topic analysis
    topic_hierarchy: Dict[str, List[str]]  # e.g., {"government": ["transport", "policy"]}
    action_tags: List[str]  # policy_implementation, stakeholder_management
    generic_topics: List[str]  # fallback to original system
    
    # Named entities (NEW)
    organizations: List[str]
    people: List[str]
    locations: List[str]
    projects: List[str]
    dates: List[str]
    
    # Content classification (NEW)
    content_type: str  # hook, evidence, insight, story, transition
    narrative_completeness: float  # 0-1, how complete is this story
    quotable_moments: List[str]  # potential blog quotes
    
    # Conversation dynamics
    contains_question: bool
    contains_answer: bool
    emotion_tone: str
    confidence_level: str  # high, medium, low based on language
    
    # Blog-specific (NEW)
    blog_relevance_score: float  # 0-1
    story_arc_position: str  # problem, solution, outcome, context
    actionable_insights: List[str]
    
    # Cross-reference detection (NEW)
    references_chunks: List[Dict[str, any]]  # Cross-references to other chunks
    reference_detection_enabled: bool  # Whether reference detection was used
    reference_processing_time: float  # Time taken for reference detection
    
    # Technical metadata
    processing_date: str
    embedding_model: str
    file_hash: str
    source_file: str
    start_timestamp: Optional[str]
    end_timestamp: Optional[str]
    start_line_number: int
    end_line_number: int
    
    # Overlap handling (ENHANCED)
    has_overlap_from_previous: bool
    overlap_word_count: int
    overlap_line_count: int
    overlap_speakers: List[str]
    overlap_content_preview: str


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding and enhanced metadata."""
    text: str
    metadata: EnhancedChunkMetadata
    embedding: List[float]


class EnhancedSemanticChunker:
    """Improved chunker with consistent sizing and overlap."""
    
    def __init__(self, target_words: Tuple[int, int] = (600, 800), 
                 overlap_words: Tuple[int, int] = (100, 150), 
                 overlap_ratio: float = 0.15):
        self.min_words, self.max_words = target_words
        self.min_overlap_words, self.max_overlap_words = overlap_words
        self.overlap_ratio = overlap_ratio  # Keep for backward compatibility
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # Topic transition indicators
        self.topic_transitions = [
            'changing topic', 'moving on', 'different subject', 'next question',
            'shifting to', 'let me ask', 'another thing', 'different issue',
            'changing tack', 'on to', 'regarding', 'what about'
        ]
        
        # Sentence boundary helpers
        self.sentence_enders = {'.', '!', '?'}
        self.quote_enders = {'."', '!"', '?"', '."', '!"', '?"'}  # Including smart quotes
    
    def chunk_transcript(self, parsed_lines: List[TranscriptLine]) -> List[Tuple[str, Dict]]:
        """Create consistent semantic chunks with overlap."""
        
        # Filter conversation lines
        invalid_speakers = ['Policy unstuck interview', 'Meeting ended after']
        conversation_lines = [line for line in parsed_lines 
                             if line.speaker and line.text and 
                             line.speaker not in invalid_speakers and 
                             not line.is_metadata]
        
        if not conversation_lines:
            return []
        
        chunks = []
        current_chunk = []
        i = 0
        overlap_from_previous = []
        
        while i < len(conversation_lines):
            # Build chunk to target word count
            current_chunk, next_start = self._build_consistent_chunk(
                conversation_lines, i, current_chunk
            )
            
            if current_chunk:
                # Calculate overlap metadata
                overlap_info = self._calculate_overlap_info(
                    overlap_from_previous, current_chunk, len(chunks)
                )
                
                chunk_text, chunk_info = self._finalize_chunk(current_chunk, overlap_info)
                if chunk_text:
                    chunks.append((chunk_text, chunk_info))
            
            # Prepare overlap for next chunk
            if chunks and next_start < len(conversation_lines):
                overlap_lines = self._get_overlap_lines(current_chunk)
                overlap_from_previous = overlap_lines
                current_chunk = overlap_lines
            else:
                overlap_from_previous = []
                current_chunk = []
            
            i = next_start
        
        return chunks
    
    def _build_consistent_chunk(self, lines: List[TranscriptLine], start_idx: int, 
                               existing_chunk: List[TranscriptLine]) -> Tuple[List[TranscriptLine], int]:
        """Build a chunk with consistent word count."""
        
        chunk = existing_chunk.copy()
        word_count = sum(len(line.text.split()) for line in chunk)
        i = start_idx
        
        while i < len(lines) and word_count < self.max_words:
            line = lines[i]
            line_words = len(line.text.split())
            
            # Check if adding this line would exceed max words
            if word_count + line_words > self.max_words and word_count >= self.min_words:
                break
            
            # Check for natural topic boundary
            if (word_count >= self.min_words and 
                self._is_natural_boundary(lines, i)):
                break
            
            chunk.append(line)
            word_count += line_words
            i += 1
        
        return chunk, i
    
    def _is_natural_boundary(self, lines: List[TranscriptLine], index: int) -> bool:
        """Detect natural conversation boundaries."""
        if index >= len(lines) - 1:
            return True
        
        current_line = lines[index]
        next_line = lines[index + 1]
        
        # Speaker change after complete thought
        if current_line.speaker != next_line.speaker:
            # Check if current line ends with sentence punctuation
            text = current_line.text.strip()
            if any(text.endswith(ender) for ender in self.sentence_enders.union(self.quote_enders)):
                return True
        
        # Explicit topic transition phrases
        current_text = current_line.text.lower()
        next_text = next_line.text.lower()
        
        if any(transition in next_text for transition in self.topic_transitions):
            return True
        
        return False
    
    def _get_overlap_lines(self, chunk: List[TranscriptLine]) -> List[TranscriptLine]:
        """Get lines for overlap with next chunk using smart boundary detection."""
        if not chunk:
            return []
        
        # Use fixed word target instead of ratio for more consistent overlap
        target_overlap_words = self.min_overlap_words
        max_overlap_words = self.max_overlap_words
        
        overlap_lines = []
        word_count = 0
        
        # Start from the end and work backwards
        for i, line in enumerate(reversed(chunk)):
            line_words = len(line.text.split())
            potential_count = word_count + line_words
            
            # Always add the line first
            overlap_lines.insert(0, line)
            word_count = potential_count
            
            # Check if we should stop
            if word_count >= target_overlap_words:
                # We've hit minimum target. Check if we should continue for better boundary
                if word_count <= max_overlap_words:
                    # Within acceptable range - check if this is a good stopping point
                    if self._is_good_overlap_boundary(chunk, len(chunk) - i - 1):
                        break
                    # Continue if we're not at a good boundary and have room
                    elif word_count < target_overlap_words + 20:  # Small buffer to find good boundary
                        continue
                    else:
                        break  # Stop anyway to avoid going too far
                else:
                    # We've exceeded max - remove this line and stop
                    overlap_lines.pop(0)
                    word_count -= line_words
                    break
        
        return overlap_lines
    
    def _is_good_overlap_boundary(self, chunk: List[TranscriptLine], line_index: int) -> bool:
        """Determine if this is a good place to start overlap."""
        if line_index <= 0 or line_index >= len(chunk):
            return True
        
        current_line = chunk[line_index]
        previous_line = chunk[line_index - 1] if line_index > 0 else None
        
        # Prefer boundaries that preserve story continuity
        text = current_line.text.strip()
        
        # Good boundaries:
        # 1. Speaker changes
        if previous_line and previous_line.speaker != current_line.speaker:
            return True
        
        # 2. Complete sentences
        if any(text.endswith(ender) for ender in self.sentence_enders.union(self.quote_enders)):
            return True
        
        # 3. Story/topic transitions
        text_lower = text.lower()
        if any(transition in text_lower for transition in self.topic_transitions):
            return True
        
        return False
    
    def _calculate_overlap_info(self, overlap_lines: List[TranscriptLine], 
                               full_chunk: List[TranscriptLine], chunk_index: int) -> Dict[str, any]:
        """Calculate overlap metadata for tracking and deduplication."""
        if not overlap_lines:
            return {
                'has_overlap_from_previous': False,
                'overlap_word_count': 0,
                'overlap_line_count': 0,
                'overlap_speakers': [],
                'overlap_content_preview': ''
            }
        
        overlap_text = "\n".join([f"{line.speaker}: {line.text}" for line in overlap_lines])
        overlap_speakers = list(set([line.speaker for line in overlap_lines if line.speaker]))
        
        return {
            'has_overlap_from_previous': True,
            'overlap_word_count': sum(len(line.text.split()) for line in overlap_lines),
            'overlap_line_count': len(overlap_lines),
            'overlap_speakers': overlap_speakers,
            'overlap_content_preview': overlap_text[:200] + '...' if len(overlap_text) > 200 else overlap_text,
            'overlap_start_line': overlap_lines[0].line_number if overlap_lines else None,
            'overlap_end_line': overlap_lines[-1].line_number if overlap_lines else None
        }
    
    def _finalize_chunk(self, lines: List[TranscriptLine],
                       overlap_info: Dict[str, any] = None) -> Tuple[str, Dict]:
        """Convert lines into final chunk with metadata."""
        if not lines:
            return "", {}
        
        chunk_text = "\n".join([f"{line.speaker}: {line.text}" for line in lines])
        
        # Count sentences
        sentences = sent_tokenize(chunk_text)
        
        # Extract metadata
        speakers = list(set([line.speaker for line in lines if line.speaker]))
        timestamps = [line.timestamp for line in lines if line.timestamp]
        
        chunk_info = {
            'speakers': speakers,
            'sentence_count': len(sentences),
            'start_timestamp': timestamps[0] if timestamps else None,
            'end_timestamp': timestamps[-1] if timestamps else None,
            'start_line_number': lines[0].line_number,
            'end_line_number': lines[-1].line_number,
            'word_count': len(chunk_text.split()),
            'token_count': len(self.encoding.encode(chunk_text)),
            # Add overlap tracking
            'overlap_info': overlap_info or {}
        }
        
        return chunk_text, chunk_info


class EnhancedMetadataExtractor:
    """Enhanced metadata extraction with NER and blog features."""
    
    def __init__(self, enable_reference_detection: bool = True):
        self.enable_reference_detection = enable_reference_detection
        self.reference_detector = None
        
        # Initialize reference detector if enabled
        if enable_reference_detection:
            try:
                from utils.reference_detector import ReferenceDetector
                self.reference_detector = ReferenceDetector(enable_semantic_matching=True)
                print("✅ Cross-reference detection enabled")
            except ImportError as e:
                print(f"⚠️  Reference detection unavailable: {e}")
                print("Install with: pip install scikit-learn")
                self.enable_reference_detection = False
        # Hierarchical topic taxonomy
        self.topic_hierarchy = {
            'government': {
                'transport': ['aviation', 'railway', 'roads', 'scooter'],
                'policy': ['legislation', 'regulation', 'implementation', 'manifesto'],
                'departments': ['dft', 'treasury', 'defra']
            },
            'business': {
                'consulting': ['stakeholder_management', 'client_relations'],
                'startups': ['unicorn', 'expansion', 'funding'],
                'sectors': ['transport', 'environment', 'technology']
            },
            'politics': {
                'parties': ['conservative', 'labour', 'lib_dems'],
                'processes': ['election', 'coalition', 'majority'],
                'roles': ['mp', 'minister', 'advisor', 'civil_servant']
            }
        }
        
        # Action-oriented tags
        self.action_tags = {
            'policy_implementation': ['deliver', 'implement', 'execute', 'roll out'],
            'stakeholder_management': ['engage', 'collaborate', 'coordinate', 'align'],
            'crisis_response': ['crisis', 'emergency', 'urgent', 'immediate'],
            'strategic_planning': ['strategy', 'plan', 'roadmap', 'framework'],
            'public_engagement': ['public', 'campaign', 'awareness', 'communication']
        }
        
        # Blog content classification
        self.content_classifiers = {
            'hook': ['shocking', 'surprising', 'never', 'always', 'secret', 'truth'],
            'evidence': ['data', 'research', 'study', 'evidence', 'proof', 'example'],
            'insight': ['learned', 'realize', 'understand', 'key', 'important', 'crucial'],
            'story': ['happened', 'story', 'experience', 'remember', 'time when'],
            'transition': ['however', 'meanwhile', 'additionally', 'furthermore', 'moving on']
        }
        
        # Confidence indicators
        self.confidence_indicators = {
            'high': ['definitely', 'certainly', 'absolutely', 'without doubt', 'clearly'],
            'medium': ['probably', 'likely', 'seems', 'appears', 'suggests'],
            'low': ['maybe', 'perhaps', 'might', 'possibly', 'unsure', 'think']
        }
        
        # Known entities for this domain
        self.known_entities = {
            'organizations': [
                'bird', 'mindaroo', 'dft', 'tpa', 'brunswick', 'heathrow airport limited',
                'network rail', 'tfl', 'transport for london', 'ymca', 'taylor bennett foundation'
            ],
            'projects': [
                'heathrow third runway', 'electric scooters', 'debt clock', 'hs2',
                'plastics work', 'no plastic waste initiative'
            ]
        }
    
    def extract_metadata(self, chunk_text: str, chunk_info: Dict, file_metadata: Dict, 
                        chunk_sequence: int, total_chunks: int) -> EnhancedChunkMetadata:
        """Extract comprehensive metadata with NER and blog features."""
        
        # Generate chunk ID
        chunk_id = f"{file_metadata['source_file'].replace('.md', '')}_{chunk_sequence:03d}"
        
        # Named Entity Recognition
        entities = self._extract_entities(chunk_text)
        
        # Enhanced topic analysis
        topic_hierarchy = self._extract_hierarchical_topics(chunk_text)
        action_tags = self._extract_action_tags(chunk_text)
        
        # Blog-specific analysis
        content_type = self._classify_content_type(chunk_text)
        blog_score = self._calculate_blog_relevance(chunk_text)
        story_position = self._determine_story_arc_position(chunk_text)
        quotable_moments = self._extract_quotable_moments(chunk_text)
        insights = self._extract_actionable_insights(chunk_text)
        
        # Conversation analysis
        confidence_level = self._analyze_confidence(chunk_text)
        emotion_tone = self._analyze_emotion(chunk_text)
        
        # Extract overlap information from chunk_info
        overlap_info = chunk_info.get('overlap_info', {})
        
        return EnhancedChunkMetadata(
            # Core identification
            chunk_id=chunk_id,
            chunk_sequence=chunk_sequence,
            total_chunks=total_chunks,
            
            # Content metrics
            chunk_word_count=chunk_info['word_count'],
            chunk_token_count=chunk_info['token_count'],
            sentence_count=chunk_info['sentence_count'],
            
            # Speaker analysis
            speakers_in_chunk=chunk_info['speakers'],
            primary_speaker=self._get_primary_speaker(chunk_text, chunk_info['speakers']),
            participant_count=len(chunk_info['speakers']),
            
            # Enhanced topics
            topic_hierarchy=topic_hierarchy,
            action_tags=action_tags,
            generic_topics=self._extract_generic_topics(chunk_text),
            
            # Named entities
            organizations=entities['organizations'],
            people=entities['people'],
            locations=entities['locations'],
            projects=entities['projects'],
            dates=entities['dates'],
            
            # Content classification
            content_type=content_type,
            narrative_completeness=self._assess_narrative_completeness(chunk_text),
            quotable_moments=quotable_moments,
            
            # Conversation dynamics
            contains_question='?' in chunk_text,
            contains_answer=self._contains_answer(chunk_text),
            emotion_tone=emotion_tone,
            confidence_level=confidence_level,
            
            # Blog-specific
            blog_relevance_score=blog_score,
            story_arc_position=story_position,
            actionable_insights=insights,
            
            # Cross-reference detection (defaults - filled by post-processing)
            references_chunks=[],
            reference_detection_enabled=self.enable_reference_detection,
            reference_processing_time=0.0,
            
            # Technical metadata
            processing_date=datetime.now().isoformat(),
            embedding_model="text-embedding-3-large",
            file_hash=file_metadata['file_hash'],
            source_file=file_metadata['source_file'],
            start_timestamp=chunk_info['start_timestamp'],
            end_timestamp=chunk_info['end_timestamp'],
            start_line_number=chunk_info['start_line_number'],
            end_line_number=chunk_info['end_line_number'],
            
            # Enhanced overlap tracking
            has_overlap_from_previous=overlap_info.get('has_overlap_from_previous', False),
            overlap_word_count=overlap_info.get('overlap_word_count', 0),
            overlap_line_count=overlap_info.get('overlap_line_count', 0),
            overlap_speakers=overlap_info.get('overlap_speakers', []),
            overlap_content_preview=overlap_info.get('overlap_content_preview', '')
        )
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities using spaCy and domain knowledge."""
        doc = nlp(text)
        
        entities = {
            'organizations': [],
            'people': [],
            'locations': [],
            'projects': [],
            'dates': []
        }
        
        # spaCy NER
        for ent in doc.ents:
            if ent.label_ == "ORG":
                entities['organizations'].append(ent.text)
            elif ent.label_ == "PERSON":
                entities['people'].append(ent.text)
            elif ent.label_ == "GPE":  # Geopolitical entity
                entities['locations'].append(ent.text)
            elif ent.label_ in ["DATE", "TIME"]:
                entities['dates'].append(ent.text)
        
        # Domain-specific entity matching
        text_lower = text.lower()
        for org in self.known_entities['organizations']:
            if org in text_lower:
                entities['organizations'].append(org.title())
        
        for project in self.known_entities['projects']:
            if project in text_lower:
                entities['projects'].append(project.title())
        
        # Clean and deduplicate
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def _extract_hierarchical_topics(self, text: str) -> Dict[str, List[str]]:
        """Extract topics using hierarchical taxonomy."""
        text_lower = text.lower()
        found_hierarchy = {}
        
        for main_topic, sub_topics in self.topic_hierarchy.items():
            found_subs = []
            
            for sub_category, keywords in sub_topics.items():
                if any(keyword in text_lower for keyword in keywords):
                    found_subs.append(sub_category)
            
            if found_subs:
                found_hierarchy[main_topic] = found_subs
        
        return found_hierarchy
    
    def _extract_action_tags(self, text: str) -> List[str]:
        """Extract action-oriented tags."""
        text_lower = text.lower()
        found_actions = []
        
        for action, keywords in self.action_tags.items():
            if any(keyword in text_lower for keyword in keywords):
                found_actions.append(action)
        
        return found_actions
    
    def _classify_content_type(self, text: str) -> str:
        """Classify content for blog writing."""
        text_lower = text.lower()
        scores = {}
        
        for content_type, keywords in self.content_classifiers.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[content_type] = score
        
        if not any(scores.values()):
            return 'general'
        
        return max(scores, key=scores.get)
    
    def _calculate_blog_relevance(self, text: str) -> float:
        """Calculate how relevant this chunk is for blog content."""
        text_lower = text.lower()
        
        # Factors that increase blog relevance
        relevance_factors = {
            'story_elements': ['story', 'example', 'experience', 'happened', 'remember'],
            'insights': ['learned', 'realize', 'key', 'important', 'lesson'],
            'specific_details': ['exactly', 'specifically', 'particular', 'detail'],
            'outcomes': ['result', 'outcome', 'ended up', 'finally', 'achieved']
        }
        
        score = 0
        total_possible = sum(len(keywords) for keywords in relevance_factors.values())
        
        for keywords in relevance_factors.values():
            score += sum(1 for keyword in keywords if keyword in text_lower)
        
        return min(score / total_possible, 1.0) if total_possible > 0 else 0.5
    
    def _determine_story_arc_position(self, text: str) -> str:
        """Determine position in story arc for narrative construction."""
        text_lower = text.lower()
        
        arc_indicators = {
            'problem': ['problem', 'issue', 'challenge', 'difficult', 'crisis'],
            'solution': ['solution', 'solved', 'approach', 'strategy', 'decided'],
            'outcome': ['result', 'outcome', 'ended', 'achieved', 'success', 'failed'],
            'context': ['background', 'context', 'situation', 'at the time']
        }
        
        scores = {}
        for position, keywords in arc_indicators.items():
            scores[position] = sum(1 for keyword in keywords if keyword in text_lower)
        
        if not any(scores.values()):
            return 'general'
        
        return max(scores, key=scores.get)
    
    def _extract_quotable_moments(self, text: str) -> List[str]:
        """Extract potentially quotable moments for blogs."""
        sentences = sent_tokenize(text)
        quotable = []
        
        # Look for sentences with quotable characteristics
        quotable_patterns = [
            r'"[^"]*"',  # Direct quotes
            r'I (learned|realized|discovered|found)',  # Personal insights
            r'The key (thing|point|lesson) is',  # Key insights
            r'What really (matters|works|helps) is',  # Core wisdom
        ]
        
        for sentence in sentences:
            if len(sentence.split()) >= 8:  # Minimum length for quotes
                for pattern in quotable_patterns:
                    if re.search(pattern, sentence, re.IGNORECASE):
                        quotable.append(sentence.strip())
                        break
        
        return quotable[:3]  # Limit to top 3
    
    def _extract_actionable_insights(self, text: str) -> List[str]:
        """Extract actionable insights for blog readers."""
        sentences = sent_tokenize(text)
        insights = []
        
        insight_patterns = [
            r'you (should|need to|have to|must)',
            r'(don\'t|never) (do|try|attempt)',
            r'(always|make sure|ensure) (you|that)',
            r'the (best|key) (way|approach) is',
        ]
        
        for sentence in sentences:
            for pattern in insight_patterns:
                if re.search(pattern, sentence, re.IGNORECASE):
                    insights.append(sentence.strip())
                    break
        
        return insights[:2]  # Limit to top 2
    
    def _analyze_confidence(self, text: str) -> str:
        """Analyze confidence level of statements."""
        text_lower = text.lower()
        
        scores = {}
        for level, keywords in self.confidence_indicators.items():
            scores[level] = sum(1 for keyword in keywords if keyword in text_lower)
        
        if not any(scores.values()):
            return 'medium'
        
        return max(scores, key=scores.get)
    
    def _assess_narrative_completeness(self, text: str) -> float:
        """Assess how complete a narrative this chunk contains."""
        text_lower = text.lower()
        
        # Elements of complete narrative
        narrative_elements = {
            'setting': ['when', 'where', 'at the time', 'during'],
            'characters': ['person', 'people', 'team', 'colleague'],
            'conflict': ['problem', 'challenge', 'difficult', 'issue'],
            'resolution': ['solved', 'worked', 'succeeded', 'outcome']
        }
        
        present_elements = 0
        for element, keywords in narrative_elements.items():
            if any(keyword in text_lower for keyword in keywords):
                present_elements += 1
        
        return present_elements / len(narrative_elements)
    
    def _get_primary_speaker(self, chunk_text: str, speakers: List[str]) -> Optional[str]:
        """Determine primary speaker by word count."""
        if not speakers:
            return None
        if len(speakers) == 1:
            return speakers[0]
        
        speaker_word_counts = {}
        for speaker in speakers:
            # Count words for each speaker
            pattern = f"{re.escape(speaker)}:(.+?)(?={'|'.join(re.escape(s) for s in speakers if s != speaker)}:|$)"
            matches = re.findall(pattern, chunk_text, re.DOTALL)
            word_count = sum(len(match.split()) for match in matches)
            speaker_word_counts[speaker] = word_count
        
        return max(speaker_word_counts, key=speaker_word_counts.get) if speaker_word_counts else speakers[0]
    
    def _extract_generic_topics(self, text: str) -> List[str]:
        """Fallback to original generic topic extraction."""
        topics = []
        text_lower = text.lower()
        
        generic_keywords = [
            'government', 'policy', 'politics', 'transport', 'environment',
            'budget', 'treasury', 'parliament', 'election', 'consultation'
        ]
        
        for keyword in generic_keywords:
            if keyword in text_lower:
                topics.append(keyword)
        
        if '?' in text:
            topics.append('question')
        
        return topics[:5]
    
    def _analyze_emotion(self, text: str) -> str:
        """Simple emotion analysis."""
        text_lower = text.lower()
        
        emotion_keywords = {
            'positive': ['good', 'great', 'excellent', 'fantastic', 'amazing', 'wonderful', 'love'],
            'negative': ['difficult', 'problem', 'issue', 'challenging', 'hard', 'tough', 'struggle', 'bad'],
            'neutral': ['okay', 'fine', 'alright', 'standard', 'normal', 'regular']
        }
        
        scores = {}
        for emotion, keywords in emotion_keywords.items():
            scores[emotion] = sum(1 for keyword in keywords if keyword in text_lower)
        
        if not any(scores.values()):
            return 'neutral'
        
        return max(scores, key=scores.get)
    
    def _contains_answer(self, text: str) -> bool:
        """Check if chunk contains answer patterns."""
        answer_patterns = ['yes,', 'no,', 'i think', 'i believe', 'in my opinion', 'actually', 'well,']
        text_lower = text.lower()
        return any(pattern in text_lower for pattern in answer_patterns)
    
    def process_chunks_with_references(self, chunks_with_metadata: List[Tuple[str, EnhancedChunkMetadata]]) -> List[Tuple[str, EnhancedChunkMetadata]]:
        """Process all chunks and add cross-reference detection."""
        
        if not self.enable_reference_detection or not self.reference_detector:
            print("⚠️  Reference detection disabled - returning chunks unchanged")
            return chunks_with_metadata
        
        print(f"🔗 Processing {len(chunks_with_metadata)} chunks for cross-references...")
        reference_start_time = time.time()
        
        try:
            # Detect references across all chunks
            all_references = self.reference_detector.detect_all_references(chunks_with_metadata)
            reference_processing_time = time.time() - reference_start_time
            
            # Update metadata with detected references
            updated_chunks = []
            total_references = 0
            
            for chunk_text, metadata in chunks_with_metadata:
                chunk_id = metadata.chunk_id
                chunk_references = all_references.get(chunk_id, [])
                formatted_references = []
                
                if chunk_references:
                    formatted_references = self.reference_detector.format_references_for_metadata(
                        chunk_references
                    )
                    total_references += len(chunk_references)
                
                # Create new metadata with updated reference fields
                # We need to replace the dataclass fields
                updated_metadata = EnhancedChunkMetadata(
                    # Copy all existing fields
                    chunk_id=metadata.chunk_id,
                    chunk_sequence=metadata.chunk_sequence,
                    total_chunks=metadata.total_chunks,
                    chunk_word_count=metadata.chunk_word_count,
                    chunk_token_count=metadata.chunk_token_count,
                    sentence_count=metadata.sentence_count,
                    speakers_in_chunk=metadata.speakers_in_chunk,
                    primary_speaker=metadata.primary_speaker,
                    participant_count=metadata.participant_count,
                    topic_hierarchy=metadata.topic_hierarchy,
                    action_tags=metadata.action_tags,
                    generic_topics=metadata.generic_topics,
                    organizations=metadata.organizations,
                    people=metadata.people,
                    locations=metadata.locations,
                    projects=metadata.projects,
                    dates=metadata.dates,
                    content_type=metadata.content_type,
                    narrative_completeness=metadata.narrative_completeness,
                    quotable_moments=metadata.quotable_moments,
                    contains_question=metadata.contains_question,
                    contains_answer=metadata.contains_answer,
                    emotion_tone=metadata.emotion_tone,
                    confidence_level=metadata.confidence_level,
                    blog_relevance_score=metadata.blog_relevance_score,
                    story_arc_position=metadata.story_arc_position,
                    actionable_insights=metadata.actionable_insights,
                    processing_date=metadata.processing_date,
                    embedding_model=metadata.embedding_model,
                    file_hash=metadata.file_hash,
                    source_file=metadata.source_file,
                    start_timestamp=metadata.start_timestamp,
                    end_timestamp=metadata.end_timestamp,
                    start_line_number=metadata.start_line_number,
                    end_line_number=metadata.end_line_number,
                    has_overlap_from_previous=metadata.has_overlap_from_previous,
                    overlap_word_count=metadata.overlap_word_count,
                    overlap_line_count=metadata.overlap_line_count,
                    overlap_speakers=metadata.overlap_speakers,
                    overlap_content_preview=metadata.overlap_content_preview,
                    
                    # Update reference fields
                    references_chunks=formatted_references,
                    reference_detection_enabled=True,
                    reference_processing_time=reference_processing_time
                )
                
                updated_chunks.append((chunk_text, updated_metadata))
            
            print(f"✅ Cross-reference detection completed in {reference_processing_time:.3f}s")
            print(f"📊 Found {total_references} references across {len(all_references)} chunks")
            
            return updated_chunks
            
        except Exception as e:
            print(f"❌ Reference detection failed: {e}")
            print("Returning chunks without cross-references")
            return chunks_with_metadata


# Enhanced TranscriptParser (same as original)
class TranscriptParser:
    """Parses transcript files and extracts structured data."""
    
    def __init__(self):
        self.speaker_pattern = re.compile(r'^([A-Za-z ]+): (.+)$')
        self.timestamp_pattern = re.compile(r'^(\d{2}:\d{2}:\d{2})$')
        # NEW: Pattern for timestamp-based format (e.g., "0:00: text")
        self.timestamp_text_pattern = re.compile(r'^\s*(\d{1,2}:\d{2}):\s*(.+)$')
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
                if line_data.timestamp:
                    current_timestamp = line_data.timestamp
                elif current_timestamp and not line_data.timestamp:
                    line_data.timestamp = current_timestamp
                
                if line_data.line_number <= 5:
                    self._extract_file_metadata(line, file_metadata)
                
                parsed_lines.append(line_data)
        
        return file_metadata, parsed_lines
    
    def _parse_line(self, line: str, line_number: int) -> Optional[TranscriptLine]:
        """Parse a single line from the transcript."""
        # First try standard speaker pattern (Speaker: text)
        speaker_match = self.speaker_pattern.match(line)
        if speaker_match:
            speaker, text = speaker_match.groups()
            return TranscriptLine(
                line_number=line_number,
                speaker=speaker.strip(),
                text=text.strip(),
                timestamp=None
            )
        
        # Try timestamp-based pattern (0:00: text)
        timestamp_text_match = self.timestamp_text_pattern.match(line)
        if timestamp_text_match:
            timestamp, text = timestamp_text_match.groups()
            # Assign speaker based on conversational patterns
            speaker = self._infer_speaker_from_content(text.strip(), line_number)
            return TranscriptLine(
                line_number=line_number,
                speaker=speaker,
                text=text.strip(),
                timestamp=timestamp
            )
        
        # Try standalone timestamp pattern (00:05:00)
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
        
        return TranscriptLine(
            line_number=line_number,
            speaker=None,
            text=line.strip(),
            timestamp=None,
            is_metadata=True
        )
    
    def _infer_speaker_from_content(self, text: str, line_number: int) -> str:
        """Infer speaker based on content patterns for timestamp-based transcripts."""
        text_lower = text.lower().strip()
        
        # Question patterns (likely interviewer)
        question_indicators = [
            'what', 'how', 'why', 'when', 'where', 'who', 'which', 'can you', 'do you',
            'would you', 'could you', 'have you', 'are you', 'will you', 'did you'
        ]
        
        # Response patterns (likely interviewee/MP)
        mp_indicators = [
            'my constituency', 'as an mp', 'in parliament', 'when i was elected',
            'my office', 'my team', 'my constituents', 'in government', 'as a politician',
            'in bournemouth', 'my experience', 'i think', 'i believe', 'i would say'
        ]
        
        # Check for question patterns
        if (text.endswith('?') or 
            any(text_lower.startswith(indicator) for indicator in question_indicators)):
            return "Interviewer"
        
        # Check for MP-specific content
        if any(indicator in text_lower for indicator in mp_indicators):
            return "MP"
        
        # Use line number pattern for alternating speakers (rough heuristic)
        # Even line numbers = Interviewer, Odd = MP (after initial setup)
        if line_number % 4 < 2:  # More nuanced than simple odd/even
            return "Interviewer"
        else:
            return "MP"
    
    def _extract_file_metadata(self, line: str, metadata: Dict[str, str]):
        """Extract metadata from header lines."""
        title_match = self.metadata_patterns['title'].match(line)
        if title_match:
            metadata['title'] = title_match.group(1)
        elif any(name in line for name in ['Emma Silver', 'Tom Hashemi']) and 'Attendees' not in line:
            names = re.findall(r'([A-Z][a-z]+ [A-Z][a-z]+)', line)
            metadata['attendees'].extend(names)
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA256 hash of the file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()


def preview_enhanced_processing():
    """Preview the enhanced processing without generating embeddings."""
    print("=== Enhanced Transcript Processing Preview (WITH CROSS-REFERENCES) ===\n")
    
    # Parse transcript
    parser = TranscriptParser()
    file_metadata, parsed_lines = parser.parse_file("data/TEXT.md")
    print(f"✓ Parsed {len(parsed_lines)} lines from {file_metadata['source_file']}")
    
    # Enhanced chunking
    chunker = EnhancedSemanticChunker(target_words=(600, 800), overlap_words=(100, 150))
    chunks = chunker.chunk_transcript(parsed_lines)
    print(f"✓ Created {len(chunks)} enhanced chunks")
    
    # Enhanced metadata with reference detection
    extractor = EnhancedMetadataExtractor(enable_reference_detection=True)
    
    # Generate initial metadata for all chunks
    chunks_with_metadata = []
    for i, (chunk_text, chunk_info) in enumerate(chunks):
        metadata = extractor.extract_metadata(
            chunk_text, chunk_info, file_metadata, i+1, len(chunks)
        )
        chunks_with_metadata.append((chunk_text, metadata))
    
    print(f"✓ Generated enhanced metadata for {len(chunks_with_metadata)} chunks")
    
    # Process cross-references
    chunks_with_references = extractor.process_chunks_with_references(chunks_with_metadata)
    
    print(f"\n{'='*80}")
    print("ENHANCED CHUNKING PREVIEW WITH CROSS-REFERENCES")
    print(f"{'='*80}")
    
    total_tokens = 0
    total_words = 0
    total_references = 0
    
    for i, (chunk_text, metadata) in enumerate(chunks_with_references):
        total_tokens += metadata.chunk_token_count
        total_words += metadata.chunk_word_count
        total_references += len(metadata.references_chunks)
        
        print(f"\n--- ENHANCED CHUNK {i+1} WITH REFERENCES ---")
        print(f"ID: {metadata.chunk_id}")
        print(f"Words: {metadata.chunk_word_count} | Tokens: {metadata.chunk_token_count} | Sentences: {metadata.sentence_count}")
        print(f"Speakers: {', '.join(metadata.speakers_in_chunk)} | Primary: {metadata.primary_speaker}")
        print(f"Content Type: {metadata.content_type} | Blog Relevance: {metadata.blog_relevance_score:.2f}")
        print(f"Story Arc: {metadata.story_arc_position} | Confidence: {metadata.confidence_level}")
        
        # Show cross-references if any
        if metadata.references_chunks:
            print(f"\n🔗 CROSS-REFERENCES ({len(metadata.references_chunks)}):")
            for ref in metadata.references_chunks:
                print(f"  → {ref['chunk_id']} ({ref['reference_type']}) - {ref['confidence']:.2f}")
                print(f"    Context: \"{ref['context']}\"")
        else:
            print(f"\n🔗 CROSS-REFERENCES: None detected")
        
        # Enhanced topics
        if metadata.topic_hierarchy:
            topic_str = []
            for main_topic, subtopics in metadata.topic_hierarchy.items():
                topic_str.append(f"{main_topic}({', '.join(subtopics)})")
            print(f"Topic Hierarchy: {' | '.join(topic_str)}")
        
        if metadata.action_tags:
            print(f"Action Tags: {', '.join(metadata.action_tags)}")
        
        # Named entities
        entities = []
        if metadata.organizations:
            entities.append(f"Orgs: {', '.join(metadata.organizations[:3])}")
        if metadata.people:
            entities.append(f"People: {', '.join(metadata.people[:3])}")
        if metadata.projects:
            entities.append(f"Projects: {', '.join(metadata.projects[:2])}")
        if entities:
            print(f"Entities: {' | '.join(entities)}")
        
        # Blog features
        if metadata.quotable_moments:
            print(f"Quotable: {len(metadata.quotable_moments)} moments")
        if metadata.actionable_insights:
            print(f"Insights: {len(metadata.actionable_insights)} actionable items")
        
        # Preview content
        preview_text = chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
        print(f"\nContent Preview:\n  {preview_text}")
        print("-" * 70)
    
    print(f"\n📊 ENHANCED SUMMARY STATISTICS WITH CROSS-REFERENCES")
    print(f"Total chunks: {len(chunks_with_references)}")
    print(f"Total words: {total_words:,} | Total tokens: {total_tokens:,}")
    print(f"Average words per chunk: {total_words // len(chunks_with_references)}")
    print(f"Word range: {min(m.chunk_word_count for _, m in chunks_with_references)} - {max(m.chunk_word_count for _, m in chunks_with_references)}")
    
    # Cross-reference statistics
    chunks_with_refs = sum(1 for _, m in chunks_with_references if m.references_chunks)
    print(f"\n🔗 CROSS-REFERENCE STATISTICS:")
    print(f"Total references detected: {total_references}")
    print(f"Chunks with references: {chunks_with_refs}/{len(chunks_with_references)} ({chunks_with_refs/len(chunks_with_references)*100:.1f}%)")
    if total_references > 0:
        print(f"Average references per chunk: {total_references/len(chunks_with_references):.1f}")
        avg_confidence = sum(ref['confidence'] for _, m in chunks_with_references for ref in m.references_chunks) / total_references
        print(f"Average reference confidence: {avg_confidence:.2f}")
    
    # Reference detection performance
    sample_metadata = chunks_with_references[0][1]
    if sample_metadata.reference_detection_enabled:
        print(f"Reference detection time: {sample_metadata.reference_processing_time:.3f}s")
        processing_overhead = sample_metadata.reference_processing_time / 2.5 * 100  # Assuming ~2.5s base processing
        print(f"Processing overhead: +{processing_overhead:.1f}%")
    
    print(f"\n✅ Enhanced processing with cross-references complete!")
    print(f"💡 NEW: Cross-reference detection, conversational continuity, improved context linking")
    print(f"🎯 Ready for blog content generation with maintained narrative flow!")


if __name__ == "__main__":
    preview_enhanced_processing()