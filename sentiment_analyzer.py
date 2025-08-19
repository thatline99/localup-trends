from typing import Dict, List, Tuple
import re
from collections import defaultdict


class SentimentAnalyzer:
    def __init__(self):
        # 긍정 어휘 사전
        self.positive_words = {
            "좋다", "좋은", "좋았", "훌륭", "멋진", "아름다운", "예쁜", "깔끔", "편리", "만족",
            "추천", "최고", "완벽", "탁월", "우수", "뛰어난", "성공", "발전", "개선", "향상",
            "신선", "맛있", "저렴", "친절", "빠른", "안전", "편안", "즐거", "행복", "기쁨",
            "사랑", "감사", "고마", "도움", "유용", "효과", "효율", "쾌적", "깨끗", "신속"
        }
        
        # 부정 어휘 사전
        self.negative_words = {
            "나쁘", "싫", "싫어", "별로", "최악", "실망", "화", "짜증", "불편", "불만",
            "문제", "오류", "에러", "고장", "파손", "더럽", "지저분", "늦", "느린", "비싸",
            "불친절", "무례", "거부", "반대", "위험", "어려", "힘들", "복잡", "불안", "걱정",
            "실패", "후회", "슬픔", "우울", "스트레스", "피곤", "답답", "막막", "곤란"
        }
        
        # 강도 수식어
        self.intensifiers = {
            "매우": 1.5, "정말": 1.5, "너무": 1.5, "아주": 1.5, "완전": 1.5,
            "진짜": 1.3, "확실히": 1.3, "분명히": 1.3, "조금": 0.5, "약간": 0.5
        }
        
        # 부정 수식어
        self.negations = {"안", "못", "없", "아니", "절대", "전혀", "결코"}
    
    def analyze_document_sentiment(self, text: str) -> Dict[str, float]:
        """문서 전체의 감성 분석"""
        if not text:
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
        
        # 텍스트를 문장 단위로 분할
        sentences = re.split(r'[.!?]', text)
        
        pos_score = 0
        neg_score = 0
        total_sentences = len(sentences)
        
        for sentence in sentences:
            if not sentence.strip():
                continue
                
            words = sentence.split()
            sentence_pos = 0
            sentence_neg = 0
            
            for i, word in enumerate(words):
                # 기본 감성 점수
                pos_base = 1 if any(pos_word in word for pos_word in self.positive_words) else 0
                neg_base = 1 if any(neg_word in word for neg_word in self.negative_words) else 0
                
                if pos_base == 0 and neg_base == 0:
                    continue
                
                # 강도 수식어 적용
                intensity = 1.0
                if i > 0:
                    prev_word = words[i-1]
                    for intensifier, multiplier in self.intensifiers.items():
                        if intensifier in prev_word:
                            intensity = multiplier
                            break
                
                # 부정 수식어 적용
                is_negated = False
                if i > 0:
                    prev_word = words[i-1]
                    if any(neg in prev_word for neg in self.negations):
                        is_negated = True
                
                # 점수 계산
                if is_negated:
                    sentence_pos += neg_base * intensity
                    sentence_neg += pos_base * intensity
                else:
                    sentence_pos += pos_base * intensity
                    sentence_neg += neg_base * intensity
            
            pos_score += sentence_pos
            neg_score += sentence_neg
        
        # 정규화
        total_score = pos_score + neg_score
        if total_score == 0:
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
        
        pos_ratio = pos_score / total_score
        neg_ratio = neg_score / total_score
        
        # 임계값 기반 분류
        if pos_ratio > 0.6:
            return {"positive": pos_ratio, "negative": neg_ratio, "neutral": 1 - pos_ratio - neg_ratio}
        elif neg_ratio > 0.6:
            return {"positive": pos_ratio, "negative": neg_ratio, "neutral": 1 - pos_ratio - neg_ratio}
        else:
            return {"positive": pos_ratio, "negative": neg_ratio, "neutral": 1 - pos_ratio - neg_ratio}
    
    def analyze_keyword_sentiment(self, keyword: str, documents: List[str], window_size: int = 10) -> Dict[str, float]:
        """특정 키워드의 감성 분석"""
        if not documents or not keyword:
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
        
        keyword_contexts = []
        
        # 키워드가 포함된 문맥 추출
        for doc in documents:
            words = doc.split()
            for i, word in enumerate(words):
                if keyword in word:
                    # 윈도우 크기만큼 주변 단어 추출
                    start = max(0, i - window_size)
                    end = min(len(words), i + window_size + 1)
                    context = " ".join(words[start:end])
                    keyword_contexts.append(context)
        
        if not keyword_contexts:
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
        
        # 문맥들의 감성 분석
        total_pos = 0
        total_neg = 0
        total_contexts = len(keyword_contexts)
        
        for context in keyword_contexts:
            sentiment = self.analyze_document_sentiment(context)
            total_pos += sentiment["positive"]
            total_neg += sentiment["negative"]
        
        # 평균 계산
        avg_pos = total_pos / total_contexts
        avg_neg = total_neg / total_contexts
        avg_neutral = 1 - avg_pos - avg_neg
        
        return {
            "positive": max(0, avg_pos),
            "negative": max(0, avg_neg),
            "neutral": max(0, avg_neutral)
        }
    
    def analyze_documents_sentiment(self, documents: List[str]) -> Dict[str, float]:
        """전체 문서 집합의 감성 분석"""
        if not documents:
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
        
        total_pos = 0
        total_neg = 0
        total_neutral = 0
        
        for doc in documents:
            sentiment = self.analyze_document_sentiment(doc)
            total_pos += sentiment["positive"]
            total_neg += sentiment["negative"]
            total_neutral += sentiment["neutral"]
        
        total_docs = len(documents)
        
        return {
            "positive": total_pos / total_docs,
            "negative": total_neg / total_docs,
            "neutral": total_neutral / total_docs
        }
    
    def classify_sentiment(self, sentiment_scores: Dict[str, float]) -> str:
        """감성 점수를 라벨로 분류"""
        pos = sentiment_scores.get("positive", 0)
        neg = sentiment_scores.get("negative", 0)
        neu = sentiment_scores.get("neutral", 0)
        
        if pos > neg and pos > neu and pos > 0.4:
            return "positive"
        elif neg > pos and neg > neu and neg > 0.4:
            return "negative"
        else:
            return "neutral"