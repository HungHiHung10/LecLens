import time
from typing import Dict, List, Any
from collections import defaultdict

from backend.core.query_parser import query_parser
from backend.core.searcher import LectureSearchEngine
from backend.audio.subtitle_parser import seconds_to_timestamp

class VideoGroundingRAG:
    """
    Video Grounding RAG Pipeline inspired by AIC 2026 KIS Retrieval notebooks:
    1. Query Parsing & Decomposition (intent, speech terms, slide keywords, query variants)
    2. Multi-Query Retrieval & Multimodal Feature Fusion
    3. Temporal Segment Grouping & Contextual Hedging
    4. Grounded Synthesis & Timestamped Evidence Generation
    """
    def __init__(self, search_engine: LectureSearchEngine, enriched_chunks: List[Dict]):
        self.search_engine = search_engine
        self.chunk_map = {c["chunk_id"]: c for c in enriched_chunks}

    def answer_query(
        self,
        query: str,
        alpha: float = 0.7,
        use_query_expansion: bool = True
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        
        # 1. Parse and decompose query
        parsed = query_parser.parse_query(query)
        variants = parsed["query_variants"] if use_query_expansion else [query]

        # 2. Multi-Query Retrieval (combines hits across query variants)
        # Weights: primary query gets 0.7, variants get 0.3 split
        variant_weights = [0.7] + [0.3 / max(1, len(variants) - 1)] * (len(variants) - 1)
        
        aggregated_scores = defaultdict(float)
        for variant, weight in zip(variants, variant_weights):
            for result in self.search_engine.search(variant, top_k=6, alpha=alpha):
                aggregated_scores[result["chunk_id"]] += weight * result["score"]

        # 3. Add Multimodal Metadata & Term Alignment Bonuses (inspired by AIC2026 pre_rerank_fusion)
        for cid in aggregated_scores:
            chunk = self.chunk_map.get(cid)
            if not chunk:
                continue
            
            bonus = 0.0
            chunk_text_lower = chunk["text"].lower()
            slide_title_lower = chunk.get("slide_title", "").lower()
            ocr_lower = chunk.get("ocr_keywords", "").lower()
            ocr_full_lower = chunk.get("ocr_text", "").lower()

            # Technical term matches in Speech OR Slide OCR
            for term in parsed["technical_terms"]:
                if term in chunk_text_lower or term in ocr_lower or term in slide_title_lower or term in ocr_full_lower:
                    bonus += 0.10

            # Slide title match
            for q_term in parsed["core_query"].split():
                if len(q_term) > 2 and (q_term in slide_title_lower or q_term in ocr_full_lower):
                    bonus += 0.06

            aggregated_scores[cid] += bonus

        # 4. Rank Candidates
        sorted_chunks = sorted(aggregated_scores.items(), key=lambda x: x[1], reverse=True)
        top_candidates = []
        for cid, agg_score in sorted_chunks[:4]:
            ch = self.chunk_map[cid]
            top_candidates.append({
                **ch,
                "rag_score": round(float(agg_score), 4)
            })

        if not top_candidates:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "query": query,
                "parsed_query": parsed,
                "answer": "Không tìm thấy đoạn nội dung nào trong bài giảng phù hợp với câu hỏi này.",
                "primary_grounding": None,
                "evidence_citations": [],
                "alternative_moments": [],
                "confidence_score": 0.0,
                "latency_ms": elapsed_ms
            }

        # 5. Temporal Consolidation for Primary Moment (Merge adjacent chunks)
        primary_chunk = top_candidates[0]
        grounded_start = primary_chunk["start"]
        grounded_end = primary_chunk["end"]
        grounded_text = primary_chunk["text"]
        slide_title = primary_chunk.get("slide_title", "")

        # Check if rank 2 is immediately adjacent to rank 1 (within 12s gap)
        if len(top_candidates) > 1:
            second_chunk = top_candidates[1]
            if abs(second_chunk["start"] - grounded_end) <= 12.0 or abs(second_chunk["end"] - grounded_start) <= 12.0:
                grounded_start = min(grounded_start, second_chunk["start"])
                grounded_end = max(grounded_end, second_chunk["end"])
                # Combine speech without duplicating phrases
                if second_chunk["text"] not in grounded_text:
                    grounded_text = f"{grounded_text} {second_chunk['text']}"

        hedged_start = max(0.0, round(grounded_start - 3.0, 2))
        hedged_end = round(grounded_end + 3.0, 2)

        # 6. Extract Verbatim Citations with Timestamps
        citations = []
        sentences = [s.strip() for s in grounded_text.split('.') if len(s.strip()) > 10]
        # Distribute timestamps along the interval for each sentence
        num_sentences = max(1, len(sentences))
        step = (grounded_end - grounded_start) / num_sentences
        for idx, sentence in enumerate(sentences[:4]):
            s_start = grounded_start + idx * step
            s_end = min(grounded_end, s_start + step)
            citations.append({
                "timestamp_str": f"{seconds_to_timestamp(s_start)} - {seconds_to_timestamp(s_end)}",
                "start": round(s_start, 2),
                "end": round(s_end, 2),
                "quote": f"{sentence}.",
                "source": "Lời giảng viên (Speech ASR)"
            })

        # 7. Generate Pedagogical Grounded Answer (RAG Generator)
        confidence = min(0.98, max(0.65, primary_chunk["rag_score"]))
        conf_label = "Cao (High)" if confidence >= 0.8 else "Trung bình (Moderate)"

        answer_text = self._synthesize_answer(
            intent=parsed["intent"],
            start_str=seconds_to_timestamp(grounded_start),
            end_str=seconds_to_timestamp(grounded_end),
            slide_title=slide_title,
            sentences=sentences
        )

        # Alternative Moments (distinct in time)
        alternative_moments = []
        for alt in top_candidates[1:4]:
            if abs(alt["start"] - grounded_start) > 40.0: # Distinct temporal cluster
                alternative_moments.append({
                    "start": alt["start"],
                    "end": alt["end"],
                    "start_str": alt["start_str"],
                    "end_str": alt["end_str"],
                    "duration": alt["duration"],
                    "slide_title": alt.get("slide_title", ""),
                    "keyframe_url": alt.get("keyframe_url"),
                    "snippet": alt["text"][:120] + "...",
                    "score": alt["rag_score"]
                })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "query": query,
            "parsed_query": parsed,
            "answer": answer_text,
            "primary_grounding": {
                "start": round(grounded_start, 2),
                "end": round(grounded_end, 2),
                "start_str": seconds_to_timestamp(grounded_start),
                "end_str": seconds_to_timestamp(grounded_end),
                "duration": round(grounded_end - grounded_start, 2),
                "hedged_start": hedged_start,
                "hedged_end": hedged_end,
                "slide_title": slide_title,
                "ocr_keywords": (
                    [k.strip() for k in primary_chunk.get("ocr_keywords", "").split(",") if k.strip()]
                    if isinstance(primary_chunk.get("ocr_keywords"), str)
                    else (primary_chunk.get("ocr_keywords") or [])
                ),
                "ocr_text": primary_chunk.get("ocr_text", ""),
                "keyframe_url": primary_chunk.get("keyframe_url"),
                "keyframe_timestamp": primary_chunk.get("keyframe_timestamp"),
                "keyframe_timestamp_str": primary_chunk.get("keyframe_timestamp_str"),
                "confidence": round(float(confidence), 3),
                "confidence_label": conf_label
            },
            "evidence_citations": citations,
            "alternative_moments": alternative_moments[:2],
            "latency_ms": elapsed_ms
        }

    @staticmethod
    def _synthesize_answer(
        intent: str,
        start_str: str,
        end_str: str,
        slide_title: str,
        sentences: List[str]
    ) -> str:
        labels = {
            "explanation": "Phần giải thích",
            "definition": "Định nghĩa",
            "comparison": "Phần so sánh",
            "example": "Ví dụ",
        }
        label = labels.get(intent, "Đoạn bài giảng liên quan")
        heading = f"{label} **[{start_str} - {end_str}]**"
        if slide_title:
            heading += f" (*{slide_title}*)"
        excerpt = " ".join(f"{sentence}." for sentence in sentences[:3])
        return f"{heading}\n\n> {excerpt}" if excerpt else heading
