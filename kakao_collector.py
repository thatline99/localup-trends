import aiohttp
import asyncio
from typing import List, Dict, Optional
import json
from urllib.parse import urlencode
import time


class KakaoCollector:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://dapi.kakao.com/v2/search"
        self.session = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            headers={"Authorization": f"KakaoAK {self.api_key}"},
            timeout=aiohttp.ClientTimeout(total=30)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def search_web(self, query: str, page: int = 1, size: int = 50) -> Optional[Dict]:
        """카카오 웹 검색 API 호출"""
        url = f"{self.base_url}/web"
        params = {
            "query": query,
            "sort": "recency",  # 최신순 정렬
            "page": page,
            "size": size
        }
        
        try:
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return data
                else:
                    print(f"API 호출 실패: {response.status}")
                    return None
        except Exception as e:
            print(f"웹 검색 오류: {e}")
            return None
    
    async def search_blog(self, query: str, page: int = 1, size: int = 50) -> Optional[Dict]:
        """카카오 블로그 검색 API 호출"""
        url = f"{self.base_url}/blog"
        params = {
            "query": query,
            "sort": "recency",
            "page": page,
            "size": size
        }
        
        try:
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return data
                else:
                    print(f"블로그 검색 실패: {response.status}")
                    return None
        except Exception as e:
            print(f"블로그 검색 오류: {e}")
            return None
    
    async def search_cafe(self, query: str, page: int = 1, size: int = 50) -> Optional[Dict]:
        """카카오 카페 검색 API 호출"""
        url = f"{self.base_url}/cafe"
        params = {
            "query": query,
            "sort": "recency",
            "page": page,
            "size": size
        }
        
        try:
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return data
                else:
                    print(f"카페 검색 실패: {response.status}")
                    return None
        except Exception as e:
            print(f"카페 검색 오류: {e}")
            return None
    
    async def collect_documents(self, area_name: str, sigungu_name: str, 
                              page_cap: int = 12, size: int = 50, 
                              concurrency: int = 3) -> List[Dict]:
        """지역 관련 문서 수집"""
        # 시드 쿼리 생성 (정리.txt에 따라 2종류)
        full_region = f"{area_name} {sigungu_name}".strip()
        
        queries = []
        
        # 1. 전체 지역명 (예: "경기도 수원시 장안구")
        queries.append(full_region)
        
        # 2. 시군구명만 (예: "수원시 장안구" 또는 "여수시")
        if sigungu_name:
            queries.append(sigungu_name)
        
        # 3. 시군구의 기본명만 (예: "수원시", "장안구")
        if " " in sigungu_name:
            parts = sigungu_name.split()
            # 첫 번째 부분 (시/군) 추가
            if parts[0]:
                queries.append(parts[0])
            # 마지막 부분 (구/동) 추가
            if len(parts) > 1 and parts[-1]:
                queries.append(parts[-1])
        
        # 중복 제거
        queries = list(set(queries))
        
        all_documents = []
        
        # 동시성 제한을 위한 세마포어
        semaphore = asyncio.Semaphore(concurrency)
        
        async def fetch_page(search_func, query, page):
            async with semaphore:
                await asyncio.sleep(0.1)  # API 레이트 리밋 방지
                return await search_func(query, page, size)
        
        # 각 쿼리에 대해 병렬 수집
        for query in queries:
            print(f"쿼리 '{query}' 수집 시작...")
            
            # 각 검색 타입별로 페이지 수집
            tasks = []
            
            # 웹 검색
            for page in range(1, page_cap + 1):
                task = asyncio.create_task(fetch_page(self.search_web, query, page))
                tasks.append(("web", task))
            
            # 블로그 검색
            for page in range(1, page_cap + 1):
                task = asyncio.create_task(fetch_page(self.search_blog, query, page))
                tasks.append(("blog", task))
            
            # 카페 검색
            for page in range(1, page_cap + 1):
                task = asyncio.create_task(fetch_page(self.search_cafe, query, page))
                tasks.append(("cafe", task))
            
            # 태스크 실행 및 결과 수집
            done, pending = await asyncio.wait([task for _, task in tasks], 
                                             timeout=60, return_when=asyncio.ALL_COMPLETED)
            
            # 완료되지 않은 태스크 취소
            for task in pending:
                task.cancel()
            
            # 결과 처리
            for i, (search_type, task) in enumerate(tasks):
                if task in done:
                    try:
                        result = await task
                        if result and "documents" in result:
                            for doc in result["documents"]:
                                doc["search_type"] = search_type
                                doc["query"] = query
                                all_documents.append(doc)
                    except Exception as e:
                        print(f"태스크 {i} 처리 오류: {e}")
        
        print(f"총 {len(all_documents)}개 문서 수집 완료")
        return all_documents
    
    def filter_documents(self, documents: List[Dict], text_processor) -> List[Dict]:
        """수집된 문서 필터링"""
        filtered = []
        
        for doc in documents:
            url = doc.get("url", "")
            
            # URL 유효성 검사
            if not text_processor.is_valid_url(url):
                continue
            
            # 중복 URL 제거 (간단한 방식)
            if any(existing["url"] == url for existing in filtered):
                continue
            
            filtered.append(doc)
        
        print(f"필터링 후 {len(filtered)}개 문서")
        return filtered
    
    def extract_text_from_documents(self, documents: List[Dict]) -> List[str]:
        """문서에서 텍스트 추출"""
        texts = []
        
        for doc in documents:
            # 제목과 내용 결합
            title = doc.get("title", "")
            contents = doc.get("contents", "")
            
            combined_text = f"{title} {contents}"
            if combined_text.strip():
                texts.append(combined_text)
        
        return texts