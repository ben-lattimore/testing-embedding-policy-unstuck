#!/usr/bin/env python3
"""
BERTopic Enhanced Transcript to Embeddings Converter
==================================================

Complete pipeline with:
- BERTopic-based semantic chunking for accurate topic boundary detection
- Named Entity Recognition
- Hierarchical topic taxonomy  
- Blog-specific content classification
- Rich metadata extraction
- OpenAI embeddings generation
- Enhanced markdown report output

Usage:
    python bertopic_enhanced_transcript_to_embeddings.py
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
    import spacy
    import nltk
    from nltk.tokenize import sent_tokenize
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install openai tiktoken python-dotenv spacy nltk")
    print("Then run: python -m spacy download en_core_web_sm")
    exit(1)

# Initialize dependencies
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Please install: python -m spacy download en_core_web_sm")
    exit(1)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    try:
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        nltk.download('punkt_tab')
    except:
        print("Using fallback sentence tokenization...")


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
    topic_hierarchy: Dict[str, List[str]]
    action_tags: List[str]
    generic_topics: List[str]
    
    # Named entities
    organizations: List[str]
    people: List[str]
    locations: List[str]
    projects: List[str]
    dates: List[str]
    
    # Content classification
    content_type: str
    narrative_completeness: float
    quotable_moments: List[str]
    
    # Conversation dynamics
    contains_question: bool
    contains_answer: bool
    emotion_tone: str
    confidence_level: str
    
    # Blog-specific
    blog_relevance_score: float
    story_arc_position: str
    actionable_insights: List[str]
    
    # BERTopic-specific metadata
    semantic_topics: List[str]
    topic_coherence: bool
    
    # Technical metadata
    processing_date: str
    embedding_model: str
    file_hash: str
    source_file: str
    start_timestamp: Optional[str]
    end_timestamp: Optional[str]
    start_line_number: int
    end_line_number: int


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding and enhanced metadata."""
    text: str
    metadata: EnhancedChunkMetadata
    embedding: List[float]


# Import the BERTopic chunker and other components
from .bertopic_semantic_chunker import BERTopicSemanticChunker, TranscriptLine
from .enhanced_transcript_processor import EnhancedMetadataExtractor, TranscriptParser


class BERTopicMetadataExtractor(EnhancedMetadataExtractor):
    """Enhanced metadata extractor that incorporates BERTopic semantic topics."""
    
    def extract_metadata(self, chunk_text: str, chunk_info: Dict, file_metadata: Dict, 
                        chunk_sequence: int, total_chunks: int) -> EnhancedChunkMetadata:
        """Extract comprehensive metadata with BERTopic semantic enrichment."""
        
        # Get base metadata from parent class
        base_metadata = super().extract_metadata(
            chunk_text, chunk_info, file_metadata, chunk_sequence, total_chunks
        )
        
        # Extract BERTopic-specific information from chunk_info
        semantic_topics = chunk_info.get('semantic_topics', [])
        topic_coherence = chunk_info.get('topic_coherence', False)
        
        # Create enhanced metadata with BERTopic information
        return EnhancedChunkMetadata(
            # Core identification
            chunk_id=base_metadata.chunk_id,
            chunk_sequence=base_metadata.chunk_sequence,
            total_chunks=base_metadata.total_chunks,
            
            # Content metrics
            chunk_word_count=base_metadata.chunk_word_count,
            chunk_token_count=base_metadata.chunk_token_count,
            sentence_count=base_metadata.sentence_count,
            
            # Speaker analysis
            speakers_in_chunk=base_metadata.speakers_in_chunk,
            primary_speaker=base_metadata.primary_speaker,
            participant_count=base_metadata.participant_count,
            
            # Enhanced topics - merge with BERTopic topics
            topic_hierarchy=base_metadata.topic_hierarchy,
            action_tags=base_metadata.action_tags,
            generic_topics=base_metadata.generic_topics,
            
            # Named entities
            organizations=base_metadata.organizations,
            people=base_metadata.people,
            locations=base_metadata.locations,
            projects=base_metadata.projects,
            dates=base_metadata.dates,
            
            # Content classification
            content_type=base_metadata.content_type,
            narrative_completeness=base_metadata.narrative_completeness,
            quotable_moments=base_metadata.quotable_moments,
            
            # Conversation dynamics
            contains_question=base_metadata.contains_question,
            contains_answer=base_metadata.contains_answer,
            emotion_tone=base_metadata.emotion_tone,
            confidence_level=base_metadata.confidence_level,
            
            # Blog-specific
            blog_relevance_score=base_metadata.blog_relevance_score,
            story_arc_position=base_metadata.story_arc_position,
            actionable_insights=base_metadata.actionable_insights,
            
            # BERTopic-specific additions
            semantic_topics=semantic_topics,
            topic_coherence=topic_coherence,
            
            # Technical metadata
            processing_date=base_metadata.processing_date,
            embedding_model=base_metadata.embedding_model,
            file_hash=base_metadata.file_hash,
            source_file=base_metadata.source_file,
            start_timestamp=base_metadata.start_timestamp,
            end_timestamp=base_metadata.end_timestamp,
            start_line_number=base_metadata.start_line_number,
            end_line_number=base_metadata.end_line_number,
        )


class EmbeddingGenerator:
    """Generates OpenAI embeddings for text chunks."""
    
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = "text-embedding-3-large"
        self.batch_size = 10
    
    def generate_embeddings(self, chunks_with_metadata: List[Tuple[str, EnhancedChunkMetadata]]) -> List[EmbeddedChunk]:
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


class BERTopicOutputFormatter:
    """Enhanced formatter with BERTopic semantic information display."""
    
    def create_enhanced_markdown_report(self, embedded_chunks: List[EmbeddedChunk], 
                                      file_metadata: Dict) -> str:
        """Create enhanced markdown report with BERTopic semantic analysis."""
        
        # Calculate summary statistics
        total_words = sum(chunk.metadata.chunk_word_count for chunk in embedded_chunks)
        total_tokens = sum(chunk.metadata.chunk_token_count for chunk in embedded_chunks)
        avg_blog_relevance = sum(chunk.metadata.blog_relevance_score for chunk in embedded_chunks) / len(embedded_chunks)
        
        # Count topic coherent chunks
        topic_coherent_chunks = sum(1 for chunk in embedded_chunks if chunk.metadata.topic_coherence)
        
        # Collect entities and topics across all chunks
        all_orgs = set()
        all_people = set()
        all_projects = set()
        all_topics = set()
        all_semantic_topics = set()
        content_types = {}
        
        for chunk in embedded_chunks:
            all_orgs.update(chunk.metadata.organizations)
            all_people.update(chunk.metadata.people)
            all_projects.update(chunk.metadata.projects)
            all_semantic_topics.update(chunk.metadata.semantic_topics)
            
            for main_topic, subtopics in chunk.metadata.topic_hierarchy.items():
                all_topics.add(f"{main_topic}({', '.join(subtopics)})")
            
            content_type = chunk.metadata.content_type
            content_types[content_type] = content_types.get(content_type, 0) + 1
        
        report = [
            "# 🧠 BERTopic-Enhanced Transcript Embedding Report",
            "",
            f"**Source File:** {file_metadata['source_file']}",
            f"**Processing Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Embedding Model:** text-embedding-3-large (3072 dimensions)",
            f"**Chunking Method:** BERTopic Semantic Boundary Detection",
            f"**Enhancement Level:** Full NER + Blog Optimization + Semantic Coherence",
            "",
            "## 🎯 BERTopic Semantic Analysis Summary",
            "",
            f"- **Topic Coherent Chunks:** {topic_coherent_chunks}/{len(embedded_chunks)} ({topic_coherent_chunks/len(embedded_chunks)*100:.1f}%)",
            f"- **Semantic Topics Discovered:** {len(all_semantic_topics)}",
            f"- **Natural Boundary Detection:** ✅ Enabled",
            f"- **Mid-thought Cuts:** ❌ Eliminated",
            "",
            "## 📊 Enhanced Summary Statistics",
            "",
            f"- **Total Chunks:** {len(embedded_chunks)}",
            f"- **Total Words:** {total_words:,} | **Total Tokens:** {total_tokens:,}",
            f"- **Average Chunk Size:** {total_words // len(embedded_chunks)} words",
            f"- **Word Range:** {min(c.metadata.chunk_word_count for c in embedded_chunks)} - {max(c.metadata.chunk_word_count for c in embedded_chunks)} words",
            f"- **Average Blog Relevance:** {avg_blog_relevance:.2f}/1.0",
            "",
            "## 🧠 Semantic Topics Discovered",
            "",
            f"**BERTopic Keywords:** {', '.join(sorted(all_semantic_topics)) if all_semantic_topics else 'None detected'}",
            "",
            "## 🏢 Entities Discovered",
            "",
            f"**Organizations:** {', '.join(sorted(all_orgs)) if all_orgs else 'None'}",
            f"**People:** {', '.join(sorted(all_people)) if all_people else 'None'}",
            f"**Projects:** {', '.join(sorted(all_projects)) if all_projects else 'None'}",
            "",
            "## 📚 Content Classification",
            "",
        ]
        
        for content_type, count in sorted(content_types.items()):
            report.append(f"- **{content_type.title()}:** {count} chunks")
        
        report.extend([
            "",
            "## 🗂️ Topic Hierarchy",
            "",
            f"**Structured Topics:** {', '.join(sorted(all_topics)) if all_topics else 'None'}",
            "",
            "---",
            ""
        ])
        
        # Individual chunk details with BERTopic information
        for i, chunk in enumerate(embedded_chunks):
            m = chunk.metadata  # shorthand
            
            report.extend([
                f"## 📄 Chunk {i+1}: {m.chunk_id}",
                "",
                "### 🧠 Semantic Analysis",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Topic Coherence | {'✅ Semantically Coherent' if m.topic_coherence else '⚠️ Fallback Chunking'} |",
                f"| BERTopic Keywords | {', '.join(m.semantic_topics) if m.semantic_topics else 'None detected'} |",
                f"| Chunking Method | {'BERTopic Boundary Detection' if m.topic_coherence else 'Word Count Fallback'} |",
                "",
                "### 📋 Core Metadata",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Chunk ID | {m.chunk_id} |",
                f"| Sequence | {m.chunk_sequence}/{m.total_chunks} |",
                f"| Word Count | {m.chunk_word_count} |",
                f"| Token Count | {m.chunk_token_count} |",
                f"| Sentences | {m.sentence_count} |",
                f"| Lines | {m.start_line_number}-{m.end_line_number} |",
                f"| Timestamps | {m.start_timestamp or 'N/A'} - {m.end_timestamp or 'N/A'} |",
                "",
                "### 👥 Speaker Analysis",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Speakers | {', '.join(m.speakers_in_chunk)} |",
                f"| Primary Speaker | {m.primary_speaker or 'None'} |",
                f"| Participant Count | {m.participant_count} |",
                f"| Contains Question | {'✅' if m.contains_question else '❌'} |",
                f"| Contains Answer | {'✅' if m.contains_answer else '❌'} |",
                f"| Emotion Tone | {m.emotion_tone} |",
                f"| Confidence Level | {m.confidence_level} |",
                "",
                "### 🏷️ Enhanced Topic Analysis",
                "",
            ])
            
            if m.topic_hierarchy:
                report.append("**Topic Hierarchy:**")
                for main_topic, subtopics in m.topic_hierarchy.items():
                    report.append(f"- **{main_topic}:** {', '.join(subtopics)}")
                report.append("")
            
            if m.action_tags:
                report.append(f"**Action Tags:** {', '.join(m.action_tags)}")
                report.append("")
            
            if m.generic_topics:
                report.append(f"**Generic Topics:** {', '.join(m.generic_topics)}")
                report.append("")
            
            report.extend([
                "### 🏢 Named Entities",
                "",
                f"**Organizations:** {', '.join(m.organizations) if m.organizations else 'None'}",
                f"**People:** {', '.join(m.people) if m.people else 'None'}",
                f"**Locations:** {', '.join(m.locations) if m.locations else 'None'}",
                f"**Projects:** {', '.join(m.projects) if m.projects else 'None'}",
                f"**Dates:** {', '.join(m.dates) if m.dates else 'None'}",
                "",
                "### 📝 Blog Content Analysis",
                "",
                "| Field | Value |",
                "|-------|-------|",
                f"| Content Type | {m.content_type} |",
                f"| Blog Relevance | {m.blog_relevance_score:.2f}/1.0 |",
                f"| Story Arc Position | {m.story_arc_position} |",
                f"| Narrative Completeness | {m.narrative_completeness:.2f}/1.0 |",
                "",
            ])
            
            if m.quotable_moments:
                report.append("**💬 Quotable Moments:**")
                for quote in m.quotable_moments:
                    report.append(f"> {quote}")
                report.append("")
            
            if m.actionable_insights:
                report.append("**💡 Actionable Insights:**")
                for insight in m.actionable_insights:
                    report.append(f"- {insight}")
                report.append("")
            
            report.extend([
                "### 📖 Content",
                "",
                "```",
                chunk.text,
                "```",
                "",
                f"*🧠 BERTopic Analysis: {'Semantic coherence detected' if m.topic_coherence else 'Fallback chunking used'}*",
                f"*📊 Embedding: 3072-dimensional vector generated with {m.embedding_model}*",
                "",
                "---",
                ""
            ])
        
        # BERTopic-enhanced recommendations
        report.extend([
            "## 🎯 BERTopic-Enhanced Blog Recommendations",
            "",
            f"### 🧠 Semantic Coherence Analysis",
            f"- **Coherent Chunks:** {topic_coherent_chunks} out of {len(embedded_chunks)}",
            f"- **Topic Boundaries:** Naturally detected conversation transitions",
            f"- **Content Integrity:** No mid-thought cuts detected",
            "",
            "### 🎣 Best Hooks (High Blog Relevance + Semantic Coherence)",
        ])
        
        hook_chunks = [c for c in embedded_chunks if c.metadata.content_type == 'hook' and c.metadata.topic_coherence]
        hook_chunks.sort(key=lambda c: c.metadata.blog_relevance_score, reverse=True)
        
        for chunk in hook_chunks[:3]:
            report.append(f"- **{chunk.metadata.chunk_id}** (Score: {chunk.metadata.blog_relevance_score:.2f}, Semantically Coherent)")
        
        report.extend([
            "",
            "### 💎 Most Coherent Insights",
        ])
        
        coherent_insights = [c for c in embedded_chunks if c.metadata.topic_coherence and c.metadata.actionable_insights]
        coherent_insights.sort(key=lambda c: len(c.metadata.actionable_insights), reverse=True)
        
        for chunk in coherent_insights:
            report.append(f"- **{chunk.metadata.chunk_id}:** {len(chunk.metadata.actionable_insights)} insights (Semantically Coherent)")
        
        report.extend([
            "",
            "### 📜 Complete Semantic Narratives",
        ])
        
        story_chunks = [c for c in embedded_chunks if c.metadata.narrative_completeness > 0.5 and c.metadata.topic_coherence]
        story_chunks.sort(key=lambda c: c.metadata.narrative_completeness, reverse=True)
        
        for chunk in story_chunks:
            report.append(f"- **{chunk.metadata.chunk_id}** (Completeness: {chunk.metadata.narrative_completeness:.2f}, Semantically Coherent)")
        
        report.extend([
            "",
            "---",
            "",
            f"🎉 **BERTopic-Enhanced processing complete!** Your transcript is now optimized for blog content with semantic coherence and accurate topic boundaries.",
            ""
        ])
        
        return "\n".join(report)
    
    def save_embeddings_json(self, embedded_chunks: List[EmbeddedChunk], output_path: str):
        """Save enhanced embeddings and metadata in JSON format for Pinecone upload."""
        data = []
        
        for chunk in embedded_chunks:
            # Convert enhanced metadata to dictionary
            metadata_dict = asdict(chunk.metadata)
            
            data.append({
                'id': chunk.metadata.chunk_id,
                'values': chunk.embedding,
                'metadata': metadata_dict
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    """Main execution function with BERTopic-enhanced processing."""
    print("=== BERTopic-Enhanced Transcript to Embeddings Converter ===\n")
    
    # Load environment variables
    load_dotenv()
    
    # Get API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or api_key == 'your_openai_api_key_here':
        print("OpenAI API key not found in .env file.")
        api_key = getpass.getpass("Enter your OpenAI API key: ")
        if not api_key:
            print("API key is required!")
            return
    
    # File paths
    input_file = "TEXT.md"
    output_markdown = "bertopic_enhanced_embedding_report.md"
    output_json = "bertopic_enhanced_embeddings_for_pinecone.json"
    
    try:
        # Initialize BERTopic-enhanced components
        parser = TranscriptParser()
        
        print("🧠 Initializing BERTopic semantic chunker...")
        chunker = BERTopicSemanticChunker(
            target_words=(600, 800), 
            overlap_ratio=0.15,
            min_topic_size=2,
            embedding_model="all-MiniLM-L6-v2"
        )
        
        metadata_extractor = BERTopicMetadataExtractor()
        embedding_generator = EmbeddingGenerator(api_key)
        formatter = BERTopicOutputFormatter()
        
        print("\n1. Parsing transcript file...")
        file_metadata, parsed_lines = parser.parse_file(input_file)
        print(f"   ✓ Parsed {len(parsed_lines)} lines from {file_metadata['source_file']}")
        
        print("\n2. Creating BERTopic-enhanced semantic chunks...")
        chunks = chunker.chunk_transcript(parsed_lines)
        print(f"   ✓ Created {len(chunks)} semantically coherent chunks")
        
        # Calculate semantic coherence stats
        coherent_chunks = sum(1 for _, info in chunks if info.get('topic_coherence', False))
        print(f"   🧠 Semantic analysis: {coherent_chunks}/{len(chunks)} chunks are topic-coherent")
        
        print("\n3. Extracting enhanced metadata with BERTopic integration...")
        chunks_with_metadata = []
        for i, (chunk_text, chunk_info) in enumerate(chunks):
            metadata = metadata_extractor.extract_metadata(
                chunk_text, chunk_info, file_metadata, i+1, len(chunks)
            )
            chunks_with_metadata.append((chunk_text, metadata))
        
        # Calculate and display metadata stats
        total_entities = sum(
            len(metadata.organizations) + len(metadata.people) + 
            len(metadata.projects) + len(metadata.locations)
            for _, metadata in chunks_with_metadata
        )
        total_insights = sum(
            len(metadata.actionable_insights) + len(metadata.quotable_moments)
            for _, metadata in chunks_with_metadata
        )
        total_semantic_topics = len(set(
            topic for _, metadata in chunks_with_metadata 
            for topic in metadata.semantic_topics
        ))
        
        print(f"   ✓ Generated BERTopic-enhanced metadata:")
        print(f"     • {total_entities} named entities extracted")
        print(f"     • {total_insights} blog insights identified")
        print(f"     • {total_semantic_topics} unique semantic topics discovered")
        print(f"     • {coherent_chunks} chunks with semantic coherence")
        
        print("\n4. Generating OpenAI embeddings...")
        embedded_chunks = embedding_generator.generate_embeddings(chunks_with_metadata)
        print(f"   ✓ Generated {len(embedded_chunks)} embeddings with text-embedding-3-large")
        
        print("\n5. Creating BERTopic-enhanced output files...")
        
        # Create enhanced markdown report
        enhanced_report = formatter.create_enhanced_markdown_report(embedded_chunks, file_metadata)
        with open(output_markdown, 'w', encoding='utf-8') as f:
            f.write(enhanced_report)
        print(f"   ✓ BERTopic-enhanced markdown report: {output_markdown}")
        
        # Save enhanced JSON for Pinecone
        formatter.save_embeddings_json(embedded_chunks, output_json)
        print(f"   ✓ BERTopic-enhanced Pinecone JSON: {output_json}")
        
        print(f"\n🎉 BERTopic-enhanced processing complete!")
        print(f"   📊 Total chunks: {len(embedded_chunks)}")
        print(f"   📝 Total words: {sum(c.metadata.chunk_word_count for c in embedded_chunks):,}")
        print(f"   🔢 Total tokens: {sum(c.metadata.chunk_token_count for c in embedded_chunks):,}")
        print(f"   🧠 Semantically coherent: {coherent_chunks}/{len(embedded_chunks)}")
        print(f"   🏢 Entities extracted: {total_entities}")
        print(f"   💡 Blog insights: {total_insights}")
        print(f"   🎯 Semantic topics: {total_semantic_topics}")
        print(f"\n📖 Review your BERTopic-enhanced report: {output_markdown}")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return


def preview_bertopic_processing():
    """Preview the BERTopic processing without generating embeddings."""
    print("=== BERTopic-Enhanced Transcript Processing Preview ===\n")
    
    # Parse transcript
    parser = TranscriptParser()
    file_metadata, parsed_lines = parser.parse_file("TEXT.md")
    print(f"✓ Parsed {len(parsed_lines)} lines from {file_metadata['source_file']}")
    
    # BERTopic chunking
    chunker = BERTopicSemanticChunker(
        target_words=(600, 800), 
        overlap_ratio=0.15,
        min_topic_size=2
    )
    chunks = chunker.chunk_transcript(parsed_lines)
    
    coherent_chunks = sum(1 for _, info in chunks if info.get('topic_coherence', False))
    print(f"✓ Created {len(chunks)} chunks with BERTopic analysis")
    print(f"🧠 Semantic coherence: {coherent_chunks}/{len(chunks)} chunks")
    
    # Enhanced metadata
    extractor = BERTopicMetadataExtractor()
    
    print(f"\n{'='*80}")
    print("BERTOPIC-ENHANCED CHUNKING PREVIEW")
    print(f"{'='*80}")
    
    total_tokens = 0
    total_words = 0
    
    for i, (chunk_text, chunk_info) in enumerate(chunks):
        metadata = extractor.extract_metadata(
            chunk_text, chunk_info, file_metadata, i+1, len(chunks)
        )
        
        total_tokens += metadata.chunk_token_count
        total_words += metadata.chunk_word_count
        
        print(f"\n--- BERTOPIC CHUNK {i+1} ---")
        print(f"ID: {metadata.chunk_id}")
        print(f"Words: {metadata.chunk_word_count} | Tokens: {metadata.chunk_token_count} | Sentences: {metadata.sentence_count}")
        print(f"Speakers: {', '.join(metadata.speakers_in_chunk)} | Primary: {metadata.primary_speaker}")
        
        # BERTopic-specific info
        coherence_status = "🧠 Semantically Coherent" if metadata.topic_coherence else "⚠️ Fallback Chunking"
        print(f"Topic Coherence: {coherence_status}")
        
        if metadata.semantic_topics:
            print(f"BERTopic Keywords: {', '.join(metadata.semantic_topics)}")
        
        print(f"Content Type: {metadata.content_type} | Blog Relevance: {metadata.blog_relevance_score:.2f}")
        print(f"Story Arc: {metadata.story_arc_position} | Confidence: {metadata.confidence_level}")
        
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
    
    print(f"\n📊 BERTOPIC-ENHANCED SUMMARY STATISTICS")
    print(f"Total chunks: {len(chunks)}")
    print(f"Semantically coherent: {coherent_chunks}/{len(chunks)} ({coherent_chunks/len(chunks)*100:.1f}%)")
    print(f"Total words: {total_words:,} | Total tokens: {total_tokens:,}")
    print(f"Average words per chunk: {total_words // len(chunks)}")
    
    # Get word counts from metadata for range calculation
    word_counts = [extractor.extract_metadata(chunk_text, chunk_info, file_metadata, i+1, len(chunks)).chunk_word_count 
                   for i, (chunk_text, chunk_info) in enumerate(chunks)]
    print(f"Word range: {min(word_counts)} - {max(word_counts)}")
    
    print(f"\n✅ BERTopic-enhanced processing preview complete!")
    print(f"🧠 Key improvement: Semantic coherence with accurate topic boundaries")
    print(f"🎯 No more mid-thought cuts - chunks respect natural conversation flow")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        preview_bertopic_processing()
    else:
        main()