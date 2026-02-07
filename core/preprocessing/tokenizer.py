from typing import List, Dict, Optional, Tuple, Any
import langdetect 
import spacy 
import random 
import os 

class Orchestrator:
    def __init__(self) -> None:
        self.models: Dict[str, Any] = {
            "English": spacy.load("en_core_web_sm"), 
            "German": spacy.load("de_core_news_sm"), 
            "Ukrainian": spacy.load("uk_core_news_sm"),
            "Russian": spacy.load("ru_core_news_sm"),
            "Italian": spacy.load("it_core_news_sm"),
            "Greek": spacy.load("el_core_news_sm"), 
            "Lithuanian": spacy.load("lt_core_news_sm"),
            "Portuguese": spacy.load("pt_core_news_sm"), 
            "Romanian": spacy.load("ro_core_news_sm"),
            "Swedish": spacy.load("sv_core_news_sm"),
            "Slovenian": spacy.load("sl_core_news_sm"),
            "Dutch": spacy.load("nl_core_news_sm"),
            "Finnish": spacy.load("fi_core_news_sm"),
            "Danish": spacy.load("da_core_news_sm"),
            "Croatian": spacy.load("hr_core_news_sm"),
            "Norwegian": spacy.load("nb_core_news_sm"),
            "Japanese": spacy.load("ja_core_news_sm")
        }
    def get_model(self, lang_code: str) -> Any:
        match lang_code:
            case "en":
                return self.models["English"]
            case "de":
                return self.models["German"]
            case "uk":
                return self.models["Ukrainian"]
            case "ru":
                return self.models["Russian"]
            case "it":
                return self.models["Italian"]
            case "el":
                return self.models["Greek"]
            case "lt":
                return self.models["Lithianian"]
            case "pt":
                return self.models["Portuguese"]
            case "ro":
                return self.models["Romanian"]
            case "sv":
                return self.models["Swedish"]
            case "sl":
                return self.models["Slovenian"]
            case "nl":
                return self.models["Dutch"]
            case "fi":
                return self.models["Finnish"]
            case "da":
                return self.models["Danish"]
            case "hr":
                return self.models["Croatian"]
            case "nb":
                return self.models["Norwegian"]
            case "ja":
                return self.models["Japanese"]
            case _:
                return None

class ChargeTokenizer:
    def __init__(self, text: str, lang_code: str) -> None:
        self.text: str = text 
        self.lang_code: str = lang_code 
        self.orchestrator: Orchestrator = Orchestrator()
        self.word2charge: Dict[str, Tuple[str, str]] = {}
    
    def spacy_tokenize(self) -> List[Dict[str, str]]:
        nlp = self.orchestrator.get_model(lang_code=self.lang_code)
        doc = nlp(self.text)
        tokens_list = []
        for word in doc:
            tokens_list.append({
                "text": word.text,
                "pos": word.pos_
            })
        return tokens_list
    
    def map_charges(self, spacy_list: List[Dict[str, Any]]) -> List[Tuple[str, Tuple[str, str]]]:
        charged_tokens = []
        for item in spacy_list:
            token_text = item["text"]
            pos_tag = item["pos"]
            charge = "0"
            
            if pos_tag in ["PROPN", "NOUN", "PRON", "ADJ", "X", "FW", "NUM"]:
                charge = "-"
            elif pos_tag in ["VERB", "AUX", "SYM"]:
                charge = "+"
            
            charged_tokens.append((token_text, (pos_tag, charge)))
        
        return charged_tokens # added

    def tokenize_with_charges(self, charges_list: List[Tuple[str, Tuple[str, str]]]) -> List[Tuple[str, str, str]]:
        i = 0
        n = len(charges_list)

        while i < n:
            curr_word, (curr_pos, curr_charge) = charges_list[i]
            
            # --- 0.(PUNCTUATION) ---
           
            is_hyphen = (curr_word == "-")
            
            next_is_barrier = False
            if i + 1 < n:
                 next_p = charges_list[i+1][1][0]
                 if next_p == "PUNCT" and charges_list[i+1][0] != "-":
                     next_is_barrier = True

            if (curr_pos == "PUNCT" and not is_hyphen) or next_is_barrier:
                i += 1
                continue

            # --- 1. Universal Bridge ---
            
            is_bridge = False
            if i + 2 < n:
                connector_word, (conn_pos, _) = charges_list[i + 1]
                _, (_, target_charge) = charges_list[i + 2]
                
                is_connector = conn_pos in ["CCONJ", "ADP", "SCONJ", "PART"] 
                
                if (curr_charge == "-") and is_connector and (target_charge == "-"):
                    is_bridge = True
            
            if is_bridge:
                connector_text = charges_list[i+1][0]
                target_text = charges_list[i+2][0]
                target_info = charges_list[i+2][1] 

                merged_word = f"{curr_word} {connector_text} {target_text}"
                
                charges_list[i] = (merged_word, target_info)
                del charges_list[i + 1]
                del charges_list[i + 1]
                n -= 2
                if i > 0: i -= 1 # Recoil
                continue

            # --- 2. (Lookahead +1) ---
            if i + 1 < n:
                next_word, (next_pos, next_charge) = charges_list[i + 1]
                
                is_covalent = False
                if i + 2 < n and next_word == "-":
                    is_covalent = True

                is_inverter = (curr_charge == "+") and (next_pos == "PART")
                
                is_orbital = (curr_charge == "-") and (next_pos == "NUM")
                
                is_gravity = (curr_charge == "-") and (next_charge == "-")

                if is_covalent:
                    target_text = charges_list[i+2][0]
                    target_info = charges_list[i+2][1]
                    merged_word = f"{curr_word}{next_word}{target_text}"
                    charges_list[i] = (merged_word, target_info)
                    del charges_list[i+1]; del charges_list[i+1]
                    n -= 2
                    if i > 0: i -= 1
                    continue

                if is_gravity or is_orbital or is_inverter:
                    separator = " "
                    merged_word = f"{curr_word}{separator}{next_word}"
                    
                    new_info = (curr_pos, curr_charge) if is_inverter else (next_pos, next_charge)
                    
                    charges_list[i] = (merged_word, new_info)
                    del charges_list[i + 1]
                    n -= 1
                    if i > 0: i -= 1
                    continue

            
            i += 1
        
        return [(t, p, c) for t, (p, c) in charges_list]
    
    def assign_and_get_voltage(self, tokens_with_charges: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
        circuit = []
        
        ACTION_PEAK = 40.0        
        RESTING_STATE = -70.0     
        HYPER_POLARIZED = -90.0   
        THRESHOLD = -55.0         
        WEAK_SIGNAL = 10.0        
        
        for token, pos, charge in tokens_with_charges:
            voltage = 0.0
            
            # 1. Basic potential relying on PoS tag
            match pos:
                case "VERB":
                    voltage = ACTION_PEAK  # +40 mV 
                case "AUX":
                    voltage = 20.0         # +20 mV 
                case "NOUN" | "PRON":
                    voltage = RESTING_STATE # -70 mV 
                case "PROPN":
                    voltage = HYPER_POLARIZED # -90 mV 
                case "ADJ" | "ADV":
                    voltage = THRESHOLD     # -55 mV 
                case "NUM":
                    voltage = -80.0         # Constant
                case _:
                    voltage = -10.0 if charge == "-" else 5.0 # Noise

           
            if charge == "+":
                voltage += 15.0  # (Na+)
            elif charge == "-":
                voltage -= 15.0  # (K+)
            
            # 3.Thermal Noise
            
            thermal_noise = random.uniform(-2.5, 2.5)
            final_voltage = round(voltage + thermal_noise, 2)

            circuit.append({
                "token": token,
                "pos": pos,
                "elementary_charge": charge, # +, -, 0
                "voltage_mV": final_voltage,
                "role": "driver" if final_voltage > -40 else "anchor" 
            })
            
        return circuit 