import os
import re
import logging
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np

# PDF processing libraries
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logging.warning("pdfplumber not available")

try:
    import tabula
    TABULA_AVAILABLE = True
except ImportError:
    TABULA_AVAILABLE = False
    logging.warning("tabula-py not available")

try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logging.warning("OCR libraries not available")

try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False
    logging.warning("PyPDF2 not available")

# In-script Configuration
class Config:
    PDF_EXTRACTION_METHOD = 'hybrid'  # or 'pdfplumber', 'tabula', 'ocr', 'pypdf2'
    OCR_DPI = 300
    OCR_LANGUAGE = 'eng'
    
    # Blood test features to extract
    BLOOD_TEST_FEATURES = [
        'white_blood_cells', 'red_blood_cells', 'hemoglobin', 'platelets',
        'cea', 'ca125', 'ca19_9', 'afp', 'psa', 'ca15_3', 'ca27_29'
    ]
    
    # Common name variations for parameters
    BLOOD_PARAMETER_PATTERNS = {
        'white_blood_cells': [r'wbc', r'white\s?blood\s?cell', r'leukocytes'],
        'red_blood_cells': [r'rbc', r'red\s?blood\s?cell', r'erythrocytes'],
        'hemoglobin': [r'hb', r'hgb', r'hemoglobin'],
        'platelets': [r'plt', r'platelet', r'thrombocytes'],
        'cea': [r'cea'],
        'ca125': [r'ca-?125'],
        'afp': [r'afp', r'alpha-fetoprotein'],
        'ca19_9': [r'ca-?19-?9'],
        'psa': [r'psa', r'prostate\s?specific\s?antigen'],
        'ca15_3': [r'ca-?15-?3'],
        'ca27_29': [r'ca-?27-?29']
    }

class BloodTestPDFParser:
    """
    Advanced PDF parser for extracting blood test values from medical reports
    Supports multiple extraction methods and handles various PDF formats
    """
    
    def __init__(self):
        self.config = Config()
        self.logger = logging.getLogger(__name__)
        
        # Blood parameter patterns for extraction
        self.parameter_patterns = self.config.BLOOD_PARAMETER_PATTERNS
        
        # Common unit variations
        self.unit_patterns = {
            'white_blood_cells': [r'10\^?9/l', r'x10\^?9/l', r'thou/ul', r'k/ul', r'/ul'],
            'red_blood_cells': [r'10\^?12/l', r'x10\^?12/l', r'mill/ul', r'm/ul', r'/ul'],
            'hemoglobin': [r'g/dl', r'g/l', r'gm/dl'],
            'platelets': [r'10\^?9/l', r'x10\^?9/l', r'thou/ul', r'k/ul', r'/ul'],
            'cea': [r'ng/ml', r'ug/l'],
            'ca125': [r'u/ml', r'iu/ml'],
            'afp': [r'ng/ml', r'ug/l'],
            'ca19_9': [r'u/ml', r'iu/ml'],
            'psa': [r'ng/ml', r'ug/l'],
            'ca15_3': [r'u/ml', r'iu/ml'],
            'ca27_29': [r'u/ml', r'iu/ml']
        }
        
        # Reference ranges for validation
        self.reference_ranges = {
            'white_blood_cells': (3.0, 12.0),
            'red_blood_cells': (3.5, 6.0),
            'hemoglobin': (10.0, 18.0),
            'platelets': (100, 500),
            'cea': (0.0, 10.0),
            'ca125': (0.0, 100.0),
            'afp': (0.0, 20.0),
            'ca19_9': (0.0, 100.0),
            'psa': (0.0, 10.0),
            'ca15_3': (0.0, 50.0),
            'ca27_29': (0.0, 50.0)
        }

    def extract_blood_values_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Main method to extract blood test values from PDF
        Tries multiple extraction methods and returns the best result
        """
        self.logger.info(f"Starting PDF extraction for: {pdf_path}")
        
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        extraction_results = {}
        extraction_methods = []
        
        # Try different extraction methods
        if self.config.PDF_EXTRACTION_METHOD == 'hybrid':
            extraction_methods = ['pdfplumber', 'tabula', 'ocr', 'pypdf2']
        else:
            extraction_methods = [self.config.PDF_EXTRACTION_METHOD]
        
        best_result = {'values': {}, 'confidence': 0.0, 'method': 'none'}
        
        for method in extraction_methods:
            try:
                self.logger.info(f"Trying extraction method: {method}")
                result = self._extract_with_method(pdf_path, method)
                
                # Filter out values that are None
                filtered_result = {k: v for k, v in result.items() if v is not None}
                
                extraction_results[method] = filtered_result
                
                # Calculate confidence based on number of parameters found
                confidence = len(filtered_result) / len(self.config.BLOOD_TEST_FEATURES)
                
                if confidence > best_result['confidence']:
                    best_result = {
                        'values': filtered_result,
                        'confidence': confidence,
                        'method': method
                    }
                self.logger.info(f"Method {method} succeeded. Found {len(filtered_result)} values.")
                    
            except Exception as e:
                self.logger.warning(f"Method {method} failed: {str(e)}")
                continue
        
        # Post-process and validate results
        final_result = self._post_process_results(best_result['values'])
        
        if not final_result:
            self.logger.warning("No blood test values could be extracted.")
        
        # Add missing features with a None value
        for feature in self.config.BLOOD_TEST_FEATURES:
            if feature not in final_result:
                final_result[feature] = None

        return {
            'extracted_values': final_result,
            'extraction_confidence': best_result['confidence'],
            'extraction_method': best_result['method'],
            'all_attempts': extraction_results,
            'validation_results': self._validate_extracted_values(final_result)
        }

    def _extract_with_method(self, pdf_path: str, method: str) -> Dict[str, float]:
        """Extract values using specified method"""
        if method == 'pdfplumber' and PDFPLUMBER_AVAILABLE:
            return self._extract_with_pdfplumber(pdf_path)
        elif method == 'tabula' and TABULA_AVAILABLE:
            return self._extract_with_tabula(pdf_path)
        elif method == 'ocr' and OCR_AVAILABLE:
            return self._extract_with_ocr(pdf_path)
        elif method == 'pypdf2' and PYPDF2_AVAILABLE:
            return self._extract_with_pypdf2(pdf_path)
        else:
            raise ImportError(f"Method {method} not available or not installed")

    def _extract_with_pdfplumber(self, pdf_path: str) -> Dict[str, float]:
        """Extract using pdfplumber - good for text-based PDFs"""
        extracted_values = {}
        
        with pdfplumber.open(pdf_path) as pdf:
            full_text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"
                
                # Also try to extract tables
                tables = page.extract_tables()
                for table in tables:
                    table_values = self._extract_from_table(table)
                    extracted_values.update(table_values)
        
        # Extract from text using patterns
        text_values = self._extract_from_text(full_text)
        extracted_values.update(text_values)
        
        return extracted_values

    def _extract_with_tabula(self, pdf_path: str) -> Dict[str, float]:
        """Extract using tabula - specialized for tables"""
        extracted_values = {}
        
        try:
            # Extract all tables from PDF
            tables = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True)
            
            for table in tables:
                if isinstance(table, pd.DataFrame):
                    table_values = self._extract_from_dataframe(table)
                    extracted_values.update(table_values)
                    
        except Exception as e:
            self.logger.warning(f"Tabula extraction failed: {str(e)}")
        
        return extracted_values

    def _extract_with_ocr(self, pdf_path: str) -> Dict[str, float]:
        """Extract using OCR - for scanned PDFs"""
        extracted_values = {}
        
        try:
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=self.config.OCR_DPI)
            
            full_text = ""
            for image in images:
                # Extract text using OCR
                text = pytesseract.image_to_string(
                    image, 
                    lang=self.config.OCR_LANGUAGE
                )
                full_text += text + "\n"
            
            # Extract values from OCR text
            extracted_values = self._extract_from_text(full_text)
            
        except Exception as e:
            self.logger.warning(f"OCR extraction failed: {str(e)}")
        
        return extracted_values

    def _extract_with_pypdf2(self, pdf_path: str) -> Dict[str, float]:
        """Extract using PyPDF2 - basic text extraction"""
        extracted_values = {}
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                full_text = ""
                
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n"
                
                extracted_values = self._extract_from_text(full_text)
                
        except Exception as e:
            self.logger.warning(f"PyPDF2 extraction failed: {str(e)}")
        
        return extracted_values

    def _extract_from_text(self, text: str) -> Dict[str, float]:
        """Extract blood test values from text using regex patterns"""
        extracted_values = {}
        text_lower = text.lower()
        
        for parameter, patterns in self.parameter_patterns.items():
            for pattern in patterns:
                # More precise pattern to avoid extracting wrong numbers
                # Look for the parameter name followed by a colon or equals, then the value
                regex_patterns = [
                    rf'{pattern}\s*[:=]\s*(\d+\.?\d*)',  # Pattern: value
                    rf'{pattern}\s+(\d+\.?\d*)\s*(?:×|x)?10',  # Pattern value x10
                    rf'{pattern}.*?(\d+\.?\d*)\s*(?:k/ul|/ul|g/dl|ng/ml)',  # Pattern with units
                ]
                
                for regex_pattern in regex_patterns:
                    matches = re.finditer(regex_pattern, text_lower, re.IGNORECASE)
                    
                    for match in matches:
                        try:
                            value_str = match.group(1).replace(',', '.')
                            value = float(value_str)
                            
                            # Apply unit conversion if needed
                            if parameter == 'white_blood_cells' and value > 100:
                                value = value / 1000  # Convert if in wrong units
                            elif parameter == 'red_blood_cells' and value > 10:
                                value = value / 10  # Adjust scale
                            elif parameter == 'hemoglobin' and value > 50:
                                value = value / 10  # Adjust scale
                                
                            if self._is_value_in_reasonable_range(parameter, value):
                                extracted_values[parameter] = value
                                self.logger.debug(f"Found {parameter}: {value}")
                                break
                        except (ValueError, IndexError):
                            continue
                            
                    if parameter in extracted_values:
                        break
        
        return extracted_values

    def _extract_from_table(self, table: List[List[str]]) -> Dict[str, float]:
        """Extract values from table structure"""
        extracted_values = {}
        
        for row in table:
            if not row:
                continue
            
            row_text = ' '.join([str(cell) if cell else '' for cell in row]).lower()
            
            for parameter, patterns in self.parameter_patterns.items():
                for pattern in patterns:
                    if re.search(pattern, row_text, re.IGNORECASE):
                        # Look for numeric values in this row
                        numbers = re.findall(r'(\d+[\.,]?\d*)', row_text)
                        for num_str in numbers:
                            try:
                                value_str = num_str.replace(',', '.')
                                value = float(value_str)
                                if self._is_value_in_reasonable_range(parameter, value):
                                    extracted_values[parameter] = value
                                    self.logger.debug(f"Found {parameter} in table: {value}")
                                    break
                            except ValueError:
                                continue
        
        return extracted_values

    def _extract_from_dataframe(self, df: pd.DataFrame) -> Dict[str, float]:
        """Extract values from pandas DataFrame"""
        extracted_values = {}
        
        # Convert DataFrame to string for pattern matching
        df_text = df.to_string().lower()
        
        # Try to find parameter names in column headers
        for parameter, patterns in self.parameter_patterns.items():
            for pattern in patterns:
                for col in df.columns:
                    if re.search(pattern, str(col).lower(), re.IGNORECASE):
                        # Found matching column, look for numeric values
                        for value in df[col]:
                            try:
                                numeric_value = float(str(value).replace(',', '.'))
                                if self._is_value_in_reasonable_range(parameter, numeric_value):
                                    extracted_values[parameter] = numeric_value
                                    self.logger.debug(f"Found {parameter} in DataFrame: {numeric_value}")
                                    break
                            except (ValueError, TypeError):
                                continue
        
        # Also try text-based extraction on DataFrame content
        text_values = self._extract_from_text(df_text)
        extracted_values.update(text_values)
        
        return extracted_values

    def _is_value_in_reasonable_range(self, parameter: str, value: float) -> bool:
        """Check if extracted value is within reasonable range"""
        if parameter not in self.reference_ranges:
            return True  # No range defined, accept value
        
        min_val, max_val = self.reference_ranges[parameter]
        
        # Allow some flexibility beyond reference ranges (up to 10x)
        flexible_min = min_val * 0.1
        flexible_max = max_val * 10
        
        return flexible_min <= value <= flexible_max

    def _post_process_results(self, extracted_values: Dict[str, float]) -> Dict[str, float]:
        """Post-process and clean extracted values"""
        processed_values = {}
        
        for parameter, value in extracted_values.items():
            if parameter in self.config.BLOOD_TEST_FEATURES:
                # Round to appropriate decimal places
                if parameter in ['white_blood_cells', 'red_blood_cells']:
                    processed_values[parameter] = round(value, 2)
                elif parameter == 'hemoglobin':
                    processed_values[parameter] = round(value, 1)
                elif parameter == 'platelets':
                    processed_values[parameter] = int(value)
                else:
                    processed_values[parameter] = round(value, 2)
        
        return processed_values

    def _validate_extracted_values(self, extracted_values: Dict[str, float]) -> Dict[str, Any]:
        """Validate extracted values against reference ranges"""
        validation_results = {
            'valid_parameters': [],
            'out_of_range_parameters': [],
            'missing_parameters': [],
            'overall_quality': 'Unknown'
        }
        
        for parameter in self.config.BLOOD_TEST_FEATURES:
            if parameter in extracted_values and extracted_values[parameter] is not None:
                value = extracted_values[parameter]
                if parameter in self.reference_ranges:
                    min_val, max_val = self.reference_ranges[parameter]
                    if min_val <= value <= max_val:
                        validation_results['valid_parameters'].append(parameter)
                    else:
                        validation_results['out_of_range_parameters'].append({
                            'parameter': parameter,
                            'value': value,
                            'reference_range': (min_val, max_val)
                        })
                else:
                    validation_results['valid_parameters'].append(parameter)
            else:
                validation_results['missing_parameters'].append(parameter)
        
        # Determine overall quality
        total_params = len(self.config.BLOOD_TEST_FEATURES)
        found_params = len(extracted_values) - list(extracted_values.values()).count(None)
        valid_params = len(validation_results['valid_parameters'])
        
        if found_params == 0:
            validation_results['overall_quality'] = 'Poor'
        elif valid_params >= total_params * 0.8:
            validation_results['overall_quality'] = 'Excellent'
        elif valid_params >= total_params * 0.6:
            validation_results['overall_quality'] = 'Good'
        elif valid_params >= total_params * 0.4:
            validation_results['overall_quality'] = 'Fair'
        else:
            validation_results['overall_quality'] = 'Poor'
        
        return validation_results

# Convenience function for external use
def extract_blood_values_from_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    Convenience function to extract blood values from PDF
    Returns dictionary with extracted values and metadata
    """
    parser = BloodTestPDFParser()
    return parser.extract_blood_values_from_pdf(pdf_path)

# Example usage and testing
if __name__ == "__main__":
    # Test the PDF parser
    test_pdf_path = "sample_blood_test_report.pdf"
    
    # Configure logging for better feedback
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    if os.path.exists(test_pdf_path):
        try:
            results = extract_blood_values_from_pdf(test_pdf_path)
            print("\n" + "="*50)
            print("EXTRACTION RESULTS SUMMARY")
            print("="*50)
            print(f"Extraction Method Used: {results['extraction_method']}")
            print(f"Extraction Confidence: {results['extraction_confidence']:.2%}")
            print(f"Overall Data Quality: {results['validation_results']['overall_quality']}")
            print("\nExtracted Values:")
            for param, value in results['extracted_values'].items():
                print(f"  - {param.replace('_', ' ').title()}: {value}")
            
            print("\nValidation Details:")
            print(f"  Valid Parameters Found: {len(results['validation_results']['valid_parameters'])}")
            print(f"  Parameters Out of Range: {len(results['validation_results']['out_of_range_parameters'])}")
            for item in results['validation_results']['out_of_range_parameters']:
                print(f"    - {item['parameter'].replace('_', ' ').title()}: {item['value']} (Normal range: {item['reference_range']})")
            print(f"  Parameters Not Found: {len(results['validation_results']['missing_parameters'])}")

            print("\n" + "="*50)
            print("DETAILED ATTEMPTS")
            print("="*50)
            for method, values in results['all_attempts'].items():
                print(f"Method: {method} -> Found {len(values)} values.")
            
        except FileNotFoundError as e:
            print(f"\nError: {e}")
            print("Please make sure the test PDF file exists at the specified path.")
        except Exception as e:
            print(f"\nAn unexpected error occurred: {e}")
            
    else:
        print(f"\nTest PDF not found at: {test_pdf_path}")
        print("Please place a file named 'sample_blood_test_report.pdf' in the same directory.")