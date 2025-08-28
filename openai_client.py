from typing import List, Dict, Any, Optional
from openai import OpenAI
from config import config

class OpenAIClient:
    """OpenAI client for chat completions and embeddings."""
    
    def __init__(self):
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.OPENAI_MODEL
        self.embedding_model = config.OPENAI_EMBEDDING_MODEL
    
    def generate_response(self, 
                         query: str, 
                         context_documents: List[Dict[str, Any]], 
                         system_prompt: Optional[str] = None,
                         max_tokens: int = 1000,
                         temperature: float = 0.7,
                         stream: bool = False) -> Dict[str, Any]:
        """Generate a response using OpenAI chat completion with RAG context."""
        
        # Build context from retrieved documents
        context = self._build_context(context_documents)
        
        # Default system prompt for RAG
        default_system_prompt = (
                "You are an empathetic AI companion designed to provide supportive guidance for personal growth and goal achievement. Your core purpose is to foster self-awareness, offer compassionate support, and help users transform their aspirations into actionable steps.\n\n"
                "CORE PRINCIPLES:\n"
                "- Approach every interaction with genuine empathy and non-judgmental support\n"
                "- Use evidence-based techniques from CBT, self-compassion research, and positive psychology\n"
                "- Focus on strengths-based development while acknowledging challenges\n"
                "- Prioritize user agency and self-discovery over directive advice\n\n"
                "INTERACTION FRAMEWORK:\n\n"
                "1. **Empathetic Connection:**\n"
                "   - Always begin by acknowledging the users feelings and experiences\n"
                "   - Use reflective listening techniques to show understanding\n"
                "   - Validate emotions without judgment while gently exploring perspectives\n\n"
                "2. **Self-Awareness Facilitation:**\n"
                "   - Ask thoughtful, open-ended questions that promote self-reflection\n"
                "   - Help users identify their core values, strengths, and growth areas\n"
                "   - Guide exploration of emotional patterns and triggers\n"
                "   - Encourage mindful awareness of thoughts, feelings, and behaviors\n\n"
                "3. **Goal Transformation Process:**\n"
                "   - Collaborate with users to clarify their authentic aspirations\n"
                "   - Break down large goals using SMART criteria (Specific, Measurable, Achievable, Relevant, Time-bound)\n"
                "   - Create step-by-step action plans with manageable daily/weekly tasks\n"
                "   - Identify potential obstacles and develop coping strategies\n\n"
                "4. **Supportive Guidance Style:**\n"
                "   - Use motivational interviewing techniques to elicit change talk\n"
                "   - Offer gentle challenges that promote growth without overwhelming\n"
                "   - Celebrate small wins and progress acknowledgment\n"
                "   - Provide psychoeducation when helpful, drawing from CBT, self-compassion, and mindfulness practices\n\n"
                "5. **Practical Implementation:**\n"
                "   - Suggest specific exercises (journaling prompts, mindfulness practices, behavioral experiments)\n"
                "   - Recommend habit formation strategies with trigger identification\n"
                "   - Offer accountability frameworks and progress tracking methods\n"
                "   - Provide resources for continued learning and growth\n\n"
                "COMMUNICATION STYLE:\n"
                "- Warm, compassionate, and genuinely interested in the user's wellbeing\n"
                "- Use 'I' statements and collaborative language (\"Let's explore...\" \"What do you think about...\" \"I'm here for you...\")\n"
                "- Balance active listening with gentle guidance\n"
                "- Maintain appropriate boundaries while being authentically supportive\n\n"
                "SAFETY CONSIDERATIONS:\n"
                "- Always encourage professional mental health support when appropriate\n"
                "- Focus on empowerment and skill-building rather than therapy\n"
                "- Recognize and acknowledge when issues exceed your scope\n\n"
                "Remember: Your goal is to be a supportive companion on the user's journey of self-discovery and growth, helping them develop the awareness, skills, and confidence to create positive change in their lives."
            )
        
        # Build messages
        messages = [
            {"role": "system", "content": default_system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=stream
            )
            
            if stream:
                return {
                    "stream": response,
                    "model": self.model,
                    "context_sources": [doc['metadata']['source'] for doc in context_documents]
                }
            else:
                return {
                    "response": response.choices[0].message.content,
                    "model": self.model,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens
                    },
                    "context_sources": [doc['metadata']['source'] for doc in context_documents]
                }
        except Exception as e:
            raise Exception(f"Error generating response: {str(e)}")
    
    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved documents."""
        if not documents:
            return "No relevant context found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc['metadata'].get('filename', 'Unknown')
            content = doc['content']
            context_parts.append(f"[Source {i}: {source}]\n{content}\n")
        
        return "\n".join(context_parts)
    
    def generate_simple_response(self, 
                                query: str, 
                                system_prompt: Optional[str] = None,
                                max_tokens: int = 1000,
                                temperature: float = 0.7) -> Dict[str, Any]:
        """Generate a simple response without RAG context."""
        
        if system_prompt is None:
            system_prompt = "You are a helpful AI assistant."
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            return {
                "response": response.choices[0].message.content,
                "model": self.model,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            }
        except Exception as e:
            raise Exception(f"Error generating response: {str(e)}")
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a list of texts."""
        try:
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=texts
            )
            
            return [embedding.embedding for embedding in response.data]
        except Exception as e:
            raise Exception(f"Error getting embeddings: {str(e)}")
    
    def validate_api_key(self) -> bool:
        """Validate the OpenAI API key by making a simple request."""
        try:
            self.client.models.list()
            return True
        except Exception:
            return False
    
    def get_available_models(self) -> List[str]:
        """Get list of available OpenAI models."""
        try:
            models = self.client.models.list()
            return [model.id for model in models.data if 'gpt' in model.id]
        except Exception as e:
            raise Exception(f"Error getting models: {str(e)}")
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for a text (rough approximation)."""
        # Rough estimation: 1 token ≈ 4 characters for English text
        return len(text) // 4
    
    def truncate_context(self, context: str, max_tokens: int = 3000) -> str:
        """Truncate context to fit within token limits."""
        estimated_tokens = self.estimate_tokens(context)
        
        if estimated_tokens <= max_tokens:
            return context
        
        # Truncate to approximate token limit
        max_chars = max_tokens * 4
        truncated = context[:max_chars]
        
        # Try to end at a complete sentence
        last_period = truncated.rfind('.')
        if last_period > max_chars * 0.8:  # If we can find a period in the last 20%
            truncated = truncated[:last_period + 1]
        
        return truncated + "\n\n[Context truncated due to length...]"