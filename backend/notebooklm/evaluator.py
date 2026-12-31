#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Evaluate generated answers and provide feedback when needed.
"""

import os
import json
import logging
import torch
from typing import List, Dict, Any, Optional, Tuple

# Import the RAG configuration.
from notebooklm.config import RAGConfig

# Configure logging.
logger = logging.getLogger(__name__)

class Evaluator:
    """
    RAG answer evaluator.
    Scores generated answers and records whether feedback is needed.
    """
    
    def __init__(self, config: RAGConfig = None):
        """
        Initialize the evaluator.
        
        Args:
            config: RAG configuration instance
        """
        if config is None:
            config = RAGConfig()
        
        self.rag_config = config
        self.config = self._load_config()
        logger.info("Evaluator initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load the default settings.
        
        Returns:
            Dictionary of evaluation settings
        """
        default_config = {
            "quality_threshold": 0.7,
            "max_feedback_loops": 3
        }
        
        logger.info("Using default evaluation settings")
        return default_config
    
    def evaluate_response(self, query: str, context: str, answer: str) -> Dict[str, Any]:
        """
        Evaluate the generated answer.
        
        Args:
            query: User question
            context: Retrieved context
            answer: Generated answer
            
        Returns:
            Dictionary of evaluation results
        """
        # Release unused memory.
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # Validate the inputs.
        if not query or not answer:
            logger.warning("Invalid input: the question or answer is empty.")
            return {
                "overall_score": 0.5,
                "relevance": 0.5,
                "accuracy": 0.5,
                "completeness": 0.5,
                "hallucination": 0.5,
                "suggestions": "There is too little content to evaluate.",
                "needs_improvement": True
            }
        
        # Score the answer using basic heuristics.
        try:
            # Calculate the component scores.
            relevance = 0.8 if len(answer) > 50 else 0.5
            accuracy = 0.7 if context and len(context) > 0 else 0.5
            completeness = 0.8 if len(answer) > 100 else 0.6
            hallucination = 0.2  # Lower scores indicate less hallucination.
            
            overall_score = (relevance * 0.3 + accuracy * 0.4 + 
                           completeness * 0.2 + (1 - hallucination) * 0.1)
            
            return {
                "overall_score": overall_score,
                "relevance": relevance,
                "accuracy": accuracy,
                "completeness": completeness,
                "hallucination": hallucination,
                "suggestions": "Evaluation complete.",
                "needs_improvement": overall_score < self.config.get("quality_threshold", 0.7)
            }
            
        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            return {
                "overall_score": 0.5,
                "relevance": 0.5,
                "accuracy": 0.5,
                "completeness": 0.5,
                "hallucination": 0.5,
                "suggestions": f"Evaluation failed: {str(e)}",
                "needs_improvement": True,
                "error": str(e)
            }
    
    def feedback_loop(self, query: str, results: Dict[str, Any], router, generator) -> Dict[str, Any]:
        """
        Evaluate the initial result and record feedback status.
        
        Args:
            query: User question
            results: Initial retrieval and generation results
            router: Retrieval router
            generator: Answer generator
        
        Returns:
            Results with evaluation and feedback metadata
        """
        # Release unused memory.
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        try:
            # Handle missing results.
            if not results:
                logger.warning("Cannot evaluate feedback without results.")
                return {"error": "No results available.", "feedback_loops": 0}
                
            # Evaluate the current result if needed.
            if "evaluation" not in results:
                try:
                    context = results.get('context_used', results.get('context', ''))
                    answer = results.get('answer', '')
                    evaluation = self.evaluate_response(query, context, answer)
                    results["evaluation"] = evaluation
                except Exception as e:
                    logger.error(f"Evaluation failed: {e}")
                    results["evaluation"] = {
                        "overall_score": 0.5,
                        "needs_improvement": True,
                        "error": str(e)
                    }
            
            # Return early when the answer meets the quality threshold.
            evaluation = results.get("evaluation", {})
            initial_score = evaluation.get("overall_score", 0)
            if not evaluation.get("needs_improvement", True) or initial_score >= self.config.get("quality_threshold", 0.7):
                logger.info(f"Answer quality meets the threshold ({initial_score})")
                results["feedback_loops"] = 0
                results["final_query"] = query
                return results
            
            # Record that feedback is needed.
            logger.info("Recording feedback status.")
            results["feedback_loops"] = 1
            results["final_query"] = query
            
            return results
            
        except Exception as e:
            logger.error(f"Feedback processing failed: {e}")
            results["error"] = f"Feedback processing failed: {str(e)}"
            results["feedback_loops"] = 0
            return results
