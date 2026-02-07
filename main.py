"""
SCARFACE AI: Question Answering System
Pure Physics - Zero Parameters - Zero Hallucinations
"""

from typing import List, Dict, Optional, Tuple
from core.brain.cortex import Cortex
from core.brain.neuron import Neuron
from core.learning.pathfinder import Pathfinder
from core.brain.narrator import Narrator
from core.preprocessing.tokenizer import ChargeTokenizer
from langdetect import detect


class QuestionParser:
    """
    Parse questions to extract query structure
    """
    def __init__(self, cortex: Cortex):
        self.cortex = cortex
        
    def parse(self, question: str, lang: str) -> Dict:
        """
        Extract question components using physics
        
        Returns:
            {
                'type': 'who' | 'what' | 'where' | 'when' | 'why' | 'how',
                'focus': Neuron,  # Main concept being asked about
                'constraint': List[Neuron],  # Constraining concepts
                'expected_charge': '+' | '-' | '0'  # Expected answer type
            }
        """
        # Tokenize question with physics
        tokenizer = ChargeTokenizer(question, lang)
        raw = tokenizer.spacy_tokenize()
        charged = tokenizer.map_charges(raw)
        units = tokenizer.tokenize_with_charges(charged)
        circuit = tokenizer.assign_and_get_voltage(units)
        
        # Extract question word (lowest token in question)
        q_word = circuit[0]['token'].lower() if circuit else ""
        
        # Determine question type
        q_type = self._classify_question(q_word, lang)
        
        # Find focus concept (highest voltage NOUN/VERB after q-word)
        focus_node = None
        constraint_nodes = []
        
        for item in circuit[1:]:  # Skip question word
            # Try to find existing neuron in cortex
            existing = self.cortex.get_neuron(item['token'])
            
            if not existing:
                # Concept not in knowledge base
                continue
                
            # Focus = first high-voltage anchor or driver
            if not focus_node:
                if item['pos'] in ['NOUN', 'PROPN', 'VERB']:
                    focus_node = existing
            else:
                # Additional constraints
                if item['pos'] in ['NOUN', 'PROPN', 'VERB', 'ADJ']:
                    constraint_nodes.append(existing)
        
        # Determine expected answer charge
        expected_charge = self._infer_answer_type(q_type)
        
        return {
            'type': q_type,
            'focus': focus_node,
            'constraints': constraint_nodes,
            'expected_charge': expected_charge,
            'raw_circuit': circuit
        }
    
    def _classify_question(self, q_word: str, lang: str) -> str:
        """Classify question type by question word"""
        
        # Multi-lingual question words
        WHO_WORDS = {
            'en': ['who', "who's", 'whose'],
            'uk': ['хто', 'кого', 'кому', 'ким'],
            'ru': ['кто', 'кого', 'кому', 'кем']
        }
        
        WHAT_WORDS = {
            'en': ['what', "what's"],
            'uk': ['що', 'чого'],
            'ru': ['что', 'чего']
        }
        
        WHERE_WORDS = {
            'en': ['where', "where's"],
            'uk': ['де', 'куди', 'звідки'],
            'ru': ['где', 'куда', 'откуда']
        }
        
        WHEN_WORDS = {
            'en': ['when', "when's"],
            'uk': ['коли'],
            'ru': ['когда']
        }
        
        WHY_WORDS = {
            'en': ['why'],
            'uk': ['чому', 'навіщо'],
            'ru': ['почему', 'зачем']
        }
        
        HOW_WORDS = {
            'en': ['how'],
            'uk': ['як'],
            'ru': ['как']
        }
        
        # Check each type
        for words in WHO_WORDS.values():
            if q_word in words:
                return 'who'
        
        for words in WHAT_WORDS.values():
            if q_word in words:
                return 'what'
                
        for words in WHERE_WORDS.values():
            if q_word in words:
                return 'where'
                
        for words in WHEN_WORDS.values():
            if q_word in words:
                return 'when'
                
        for words in WHY_WORDS.values():
            if q_word in words:
                return 'why'
                
        for words in HOW_WORDS.values():
            if q_word in words:
                return 'how'
        
        return 'what'  # Default
    
    def _infer_answer_type(self, q_type: str) -> str:
        """
        Infer expected electrical charge of answer
        Based on question type
        """
        if q_type == 'who':
            return '-'  # Expecting entity (NOUN/PROPN)
        elif q_type == 'what':
            return '-'  # Expecting object/concept (NOUN)
        elif q_type == 'where':
            return '-'  # Expecting location (NOUN)
        elif q_type == 'when':
            return '0'  # Expecting time expression (ADV/NUM)
        elif q_type == 'why':
            return '+'  # Expecting action/reason (VERB)
        elif q_type == 'how':
            return '0'  # Expecting manner (ADV)
        else:
            return '-'  # Default to entity


class AnswerExtractor:
    """
    Extract answer from reasoning path using physics
    """
    def __init__(self, cortex: Cortex):
        self.cortex = cortex
        self.narrator = Narrator(cortex)
        
    def extract(self, 
                path: List[Neuron], 
                query_structure: Dict,
                max_span_length: int = 10) -> Dict:
        """
        Extract answer span from path based on physics
        
        Returns:
            {
                'answer': str,
                'confidence': float,
                'reasoning_trace': List[str],
                'current_flow': List[float]
            }
        """
        if not path:
            return {
                'answer': None,
                'confidence': 0.0,
                'reasoning_trace': [],
                'current_flow': []
            }
        
        q_type = query_structure['type']
        expected_charge = query_structure['expected_charge']
        
        # Find answer candidate in path
        answer_node = self._find_answer_node(path, q_type, expected_charge)
        
        if not answer_node:
            return {
                'answer': None,
                'confidence': 0.0,
                'reasoning_trace': [n.label for n in path],
                'current_flow': []
            }
        
        # Calculate confidence via current flow
        confidence, current_trace = self._calculate_confidence(path, answer_node)
        
        # Extract answer text (may include neighbors for context)
        answer_text = self._extract_span(answer_node, path, max_span_length)
        
        return {
            'answer': answer_text,
            'confidence': confidence,
            'reasoning_trace': [n.label for n in path],
            'current_flow': current_trace,
            'answer_node': answer_node.label
        }
    
    def _find_answer_node(self, 
                          path: List[Neuron], 
                          q_type: str,
                          expected_charge: str) -> Optional[Neuron]:
        """
        Find the node in path that best matches expected answer type
        """
        candidates = []
        
        for i, node in enumerate(path):
            # Skip punctuation
            if node.pos_tag == 'PUNCT':
                continue
            
            # Type-specific filtering
            if q_type == 'who':
                # Expect NOUN/PROPN with negative charge
                if node.pos_tag in ['NOUN', 'PROPN', 'PRON']:
                    if node.elementary_charge == '-':
                        candidates.append((i, node, abs(node.intrinsic_potential)))
            
            elif q_type == 'what':
                # Expect NOUN with negative charge
                if node.pos_tag in ['NOUN', 'PROPN']:
                    if node.elementary_charge == '-':
                        candidates.append((i, node, abs(node.intrinsic_potential)))
            
            elif q_type == 'where':
                # Expect NOUN (location) with negative charge
                if node.pos_tag in ['NOUN', 'PROPN']:
                    if node.elementary_charge == '-':
                        # Bonus for location-related words
                        weight = abs(node.intrinsic_potential)
                        candidates.append((i, node, weight))
            
            elif q_type == 'when':
                # Expect ADV or NUM with neutral/negative charge
                if node.pos_tag in ['ADV', 'NUM']:
                    candidates.append((i, node, abs(node.intrinsic_potential)))
            
            elif q_type == 'why':
                # Expect VERB (action) with positive charge
                if node.pos_tag in ['VERB', 'AUX']:
                    if node.elementary_charge == '+':
                        candidates.append((i, node, abs(node.intrinsic_potential)))
            
            elif q_type == 'how':
                # Expect ADV or VERB
                if node.pos_tag in ['ADV', 'VERB']:
                    candidates.append((i, node, abs(node.intrinsic_potential)))
        
        if not candidates:
            return None
        
        # Sort by voltage magnitude (higher voltage = more important)
        candidates.sort(key=lambda x: x[2], reverse=True)
        
        return candidates[0][1]
    
    def _calculate_confidence(self, 
                             path: List[Neuron],
                             answer_node: Neuron) -> Tuple[float, List[float]]:
        """
        Calculate answer confidence via current flow analysis
        """
        if not path or len(path) < 2:
            return 0.0, []
        
        # Calculate currents along path
        currents = []
        total_current = 0.0
        
        for i in range(len(path) - 1):
            source = path[i]
            target = path[i + 1]
            
            # Find synapse
            syn = None
            for s in source.synapses:
                if s.target == target:
                    syn = s
                    break
            
            if syn:
                # Calculate current: I = ΔU / R
                delta_u = source.intrinsic_potential - target.intrinsic_potential
                
                # Only forward current counts
                if delta_u > 0:
                    current = delta_u / syn.resistance
                else:
                    current = 0.1  # Weak backflow
                
                currents.append(current)
                total_current += current
        
        # Average current as confidence proxy
        if currents:
            avg_current = total_current / len(currents)
            # Normalize to [0, 1]
            # High current (>10A) = high confidence
            confidence = min(avg_current / 10.0, 1.0)
        else:
            confidence = 0.0
        
        return confidence, currents
    
    def _extract_span(self,
                     answer_node: Neuron,
                     path: List[Neuron],
                     max_length: int) -> str:
        """
        Extract answer span (may include neighbors)
        """
        # Find answer position in path
        try:
            idx = path.index(answer_node)
        except ValueError:
            return answer_node.label
        
        # Extract window around answer
        start = max(0, idx - 1)
        end = min(len(path), idx + 2)
        
        span_nodes = path[start:end]
        
        # Filter out punctuation
        span_words = [n.label for n in span_nodes if n.pos_tag != 'PUNCT']
        
        return " ".join(span_words)


class QuestionAnswering:
    """
    Complete QA System - Pure Physics
    """
    def __init__(self):
        self.cortex = Cortex()
        self.pathfinder = Pathfinder(self.cortex)
        self.parser = QuestionParser(self.cortex)
        self.extractor = AnswerExtractor(self.cortex)
    
    def ingest_text(self, text: str) -> None:
        """
        Load context into knowledge graph
        """
        lang = detect(text)
        tokenizer = ChargeTokenizer(text, lang)
        
        # Tokenize with physics
        raw = tokenizer.spacy_tokenize()
        charged = tokenizer.map_charges(raw)
        units = tokenizer.tokenize_with_charges(charged)
        circuit = tokenizer.assign_and_get_voltage(units)
        
        # Build graph
        last_n = None
        for item in circuit:
            curr_n = self.cortex.register_neuron(
                item["token"],
                item["pos"],
                item["voltage_mV"],
                item["elementary_charge"]
            )
            
            if last_n:
                # Connect with calculated resistance
                last_n.connect(curr_n, resistance=10.0)
            
            last_n = curr_n
    
    def answer(self, question: str, max_depth: int = 10) -> Dict:
        """
        Answer question using pure physics
        
        Returns:
            {
                'answer': str,
                'confidence': float,
                'reasoning': str,
                'trace': List[str]
            }
        """
        # 1. Parse question
        lang = detect(question)
        query_structure = self.parser.parse(question, lang)
        
        if not query_structure['focus']:
            return {
                'answer': "Cannot find concept in knowledge base",
                'confidence': 0.0,
                'reasoning': "No matching neurons found",
                'trace': []
            }
        
        # 2. Find reasoning path via A*
        start_node = query_structure['focus']
        
        # Search for answer (ends at punctuation typically)
        path = self.pathfinder.find_path(
            start_node=start_node,
            end_node=None,
            max_depth=max_depth,
            beam_width=5
        )
        
        if not path:
            return {
                'answer': "No reasoning path found",
                'confidence': 0.0,
                'reasoning': "Deadlock in graph search",
                'trace': []
            }
        
        # 3. Extract answer from path
        result = self.extractor.extract(path, query_structure)
        
        if not result['answer']:
            return {
                'answer': "Cannot determine answer",
                'confidence': 0.0,
                'reasoning': f"Path found but no {query_structure['type']} answer",
                'trace': result['reasoning_trace']
            }
        
        # 4. Format response
        reasoning_text = " → ".join(result['reasoning_trace'][:5])
        
        return {
            'answer': result['answer'],
            'confidence': result['confidence'],
            'reasoning': reasoning_text,
            'trace': result['reasoning_trace'],
            'current_flow': result.get('current_flow', [])
        }


# ============================================================================
# DEMO USAGE
# ============================================================================

if __name__ == "__main__":
    # Initialize QA system
    qa = QuestionAnswering()
    
    # Load Ukrainian contract context
    context = """
    Стартап ScarfaceAI підписав важливий контракт з агрохолдингом Кернел.
    Головна мета співпраці — створення автономних дронів для полів.
    Ця технологія використовує штучний інтелект для аналізу ґрунту.
    Угода суворо забороняє передачу алгоритмів третім особам.
    Служба безпеки гарантує повну конфіденційність усіх даних.
    Однак системний адміністратор порушив умови договору вчора ввечері.
    Він спробував скопіювати вихідний код на зовнішній диск.
    Система захисту миттєво виявила аномальну активність на сервері.
    Шлюз автоматично заблокував доступ користувача до бази даних.
    """
    
    qa.ingest_text(context)
    
    # Test questions
    questions = [
        "Хто порушив договір?",
        "Що порушив адміністратор?",
        "Коли відбулось порушення?",
        "Що зробила система захисту?",
        "Чому заблокували доступ?"
    ]
    
    for q in questions:
        print(f"\nQ: {q}")
        result = qa.answer(q)
        print(f"A: {result['answer']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Reasoning: {result['reasoning']}")