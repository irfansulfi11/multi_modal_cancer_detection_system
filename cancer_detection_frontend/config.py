import os
from datetime import timedelta

# --- FIX: Define the absolute base directory of the application ---
# This ensures that all file paths are correct, regardless of where the script is run from.
basedir = os.path.abspath(os.path.dirname(__file__))

class Config:
    """Application configuration class"""
    
    # =================================================================
    # BASIC FLASK CONFIGURATION
    # =================================================================
    SECRET_KEY = 'a-very-strong-and-static-secret-key-for-development'
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    # =================================================================
    # FILE UPLOAD CONFIGURATION
    # =================================================================
    # --- FIX: Use the base directory to build paths ---
    UPLOAD_FOLDER = os.path.join(basedir, 'uploads')
    
    # Maximum file sizes (in bytes)
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB max file size
    MAX_PDF_SIZE = 20 * 1024 * 1024        # 20MB for PDFs
    MAX_IMAGE_SIZE = 30 * 1024 * 1024      # 30MB for images
    
    # Allowed file extensions
    ALLOWED_PDF_EXTENSIONS = {'pdf'}
    ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff', 'tif', 'bmp'}
    
    # File cleanup settings
    CLEANUP_UPLOADED_FILES = True
    FILE_RETENTION_HOURS = 24  # Keep files for 24 hours
    
    # =================================================================
    # MODEL CONFIGURATION
    # =================================================================
    # --- FIX: Use the base directory to build paths ---
    BLOOD_MODEL_PATH = os.path.join(basedir, 'trained_models', 'cancer_detection_model.joblib')
    BREAST_MODEL_PATH = os.path.join(basedir, 'trained_models', 'best_breast_cancer_model.pth')
    TRAINING_DATA_PATH = os.path.join(basedir, 'trained_models', 'preprocessed_merged_cbc_dataset.csv')
    
    # Blood test parameters configuration
    BLOOD_TEST_FEATURES = [
        'white_blood_cells', 'red_blood_cells', 'hemoglobin', 'platelets',
        'cea', 'ca125', 'afp', 'ca19_9', 'psa', 'ca15_3',
        'ca27_29', 'ctcs', 'ctdna', 'rna_signature'
    ]
    
    # CBC-only features (basic blood count)
    CBC_FEATURES = ['white_blood_cells', 'red_blood_cells', 'hemoglobin', 'platelets']
    
    # Tumor marker features
    TUMOR_MARKERS = ['cea', 'ca125', 'afp', 'ca19_9', 'psa', 'ca15_3', 'ca27_29']
    
    # Advanced features
    ADVANCED_FEATURES = ['ctcs', 'ctdna', 'rna_signature']
    
    # Image model configuration
    IMAGE_INPUT_SIZE = (224, 224)
    IMAGE_CHANNELS = 3
    CLASS_NAMES = ['Normal', 'Benign', 'Malignant']
    
    # =================================================================
    # PDF PROCESSING CONFIGURATION
    # =================================================================
    # PDF processing settings
    PDF_EXTRACTION_METHOD = 'hybrid'  # 'pdfplumber', 'tabula', 'ocr', 'hybrid'
    OCR_LANGUAGE = 'eng'
    OCR_DPI = 300
    
    # Blood test parameter patterns for PDF extraction
    BLOOD_PARAMETER_PATTERNS = {
        'white_blood_cells': [
            r'wbc|white\s+blood\s+cells?|leucocytes?',
            r'4\.0\s*-\s*11\.0|4\.5\s*-\s*11\.0|4000\s*-\s*11000'
        ],
        'red_blood_cells': [
            r'rbc|red\s+blood\s+cells?|erythrocytes?',
            r'4\.0\s*-\s*5\.5|4\.2\s*-\s*5\.4|4\.5\s*-\s*5\.9'
        ],
        'hemoglobin': [
            r'hb|hgb|hemoglobin|haemoglobin',
            r'12\.0\s*-\s*16\.0|13\.0\s*-\s*17\.0|11\.5\s*-\s*15\.5'
        ],
        'platelets': [
            r'plt|platelets?|thrombocytes?',
            r'150\s*-\s*450|140\s*-\s*450|150000\s*-\s*450000'
        ],
        'cea': [
            r'cea|carcinoembryonic\s+antigen',
            r'0\s*-\s*5\.0|0\s*-\s*3\.0|<\s*5\.0'
        ],
        'ca125': [
            r'ca\s*125|cancer\s+antigen\s+125',
            r'0\s*-\s*35|<\s*35'
        ],
        'afp': [
            r'afp|alpha\s*fetoprotein',
            r'0\s*-\s*10|<\s*10'
        ],
        'ca19_9': [
            r'ca\s*19\s*-?\s*9|cancer\s+antigen\s+19\s*-?\s*9',
            r'0\s*-\s*37|<\s*37'
        ],
        'psa': [
            r'psa|prostate\s+specific\s+antigen',
            r'0\s*-\s*4\.0|<\s*4\.0'
        ]
    }
    
    # =================================================================
    # ANALYSIS CONFIGURATION
    # =================================================================
    # Prediction thresholds
    HIGH_RISK_THRESHOLD = 0.8
    MODERATE_RISK_THRESHOLD = 0.5
    LOW_RISK_THRESHOLD = 0.2
    
    # Fusion model weights
    FUSION_WEIGHTS = {
        'image_weight': 0.7,
        'blood_weight': 0.3
    }
    
    # Confidence levels
    CONFIDENCE_LEVELS = {
        'high': 0.9,
        'medium': 0.7,
        'low': 0.5
    }
    
    # =================================================================
    # VISUALIZATION CONFIGURATION
    # =================================================================
    # Grad-CAM settings
    GRADCAM_COLORMAP = 'jet'
    GRADCAM_ALPHA = 0.4
    GRADCAM_OUTPUT_SIZE = (224, 224)
    
    # Plot settings
    PLOT_DPI = 300
    PLOT_FIGSIZE = (10, 8)
    PLOT_STYLE = 'seaborn-v0_8'
    
    # Color schemes for risk levels
    RISK_COLORS = {
        'High': '#FF4444',
        'Moderate': '#FFA500', 
        'Low': '#4CAF50',
        'Unknown': '#808080'
    }
    
    # =================================================================
    # MEDICAL RECOMMENDATIONS CONFIGURATION
    # =================================================================
    MEDICAL_RECOMMENDATIONS = {
        'high_risk': {
            'timeline': '1-2 weeks',
            'specialist_referral': True,
            'primary_action': 'Immediate consultation with oncologist',
            'additional_actions': [
                'Schedule additional imaging studies',
                'Consider tissue biopsy if indicated',
                'Discuss family history with healthcare provider',
                'Review current medications with oncologist'
            ]
        },
        'moderate_risk': {
            'timeline': '2-4 weeks',
            'specialist_referral': False,
            'primary_action': 'Follow-up with primary healthcare provider',
            'additional_actions': [
                'Repeat testing may be recommended',
                'Monitor for any new symptoms',
                'Maintain regular screening schedule',
                'Consider lifestyle modifications'
            ]
        },
        'low_risk': {
            'timeline': 'As per routine screening schedule',
            'specialist_referral': False,
            'primary_action': 'Continue routine monitoring and screening',
            'additional_actions': [
                'Maintain healthy lifestyle',
                'Stay up to date with regular screenings',
                'Report any new concerning symptoms',
                'Follow standard prevention guidelines'
            ]
        }
    }
    
    # =================================================================
    # LOGGING CONFIGURATION
    # =================================================================
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = 'logs/cancer_detection.log'
    LOG_MAX_BYTES = 10 * 1024 * 1024  # 10MB
    LOG_BACKUP_COUNT = 5
    
    # =================================================================
    # SESSION CONFIGURATION
    # =================================================================
    PERMANENT_SESSION_LIFETIME = timedelta(hours=2)
    SESSION_COOKIE_SECURE = False  # Set to True in production with HTTPS
    SESSION_COOKIE_HTTPONLY = True
    
    # =================================================================
    # SECURITY CONFIGURATION
    # =================================================================
    # CSRF protection
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600  # 1 hour
    
    # Rate limiting (requests per minute)
    RATELIMIT_DEFAULT = "100 per hour"
    RATELIMIT_UPLOAD = "20 per hour"
    RATELIMIT_ANALYSIS = "10 per hour"
    
    # =================================================================
    # DEVELOPMENT/PRODUCTION SETTINGS
    # =================================================================
    @staticmethod
    def init_app(app):
        """Initialize application with configuration"""
        # Create necessary directories
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        
        # Validate model files exist
        if not os.path.exists(Config.BLOOD_MODEL_PATH):
            print(f"Warning: Blood model not found at {Config.BLOOD_MODEL_PATH}")
        
        if not os.path.exists(Config.BREAST_MODEL_PATH):
            print(f"Warning: Breast cancer model not found at {Config.BREAST_MODEL_PATH}")
        
        if not os.path.exists(Config.TRAINING_DATA_PATH):
            print(f"Warning: Training data not found at {Config.TRAINING_DATA_PATH}")

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False
    
    # More verbose logging in development
    LOG_LEVEL = 'DEBUG'
    
    # Relaxed security for development
    SESSION_COOKIE_SECURE = False

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False
    
    # Stricter security in production
    SESSION_COOKIE_SECURE = True
    WTF_CSRF_ENABLED = True
    
    # Production logging
    LOG_LEVEL = 'WARNING'
    
    # Production secret key (should be set via environment variable)
    SECRET_KEY = os.environ.get('SECRET_KEY') or os.urandom(32)

class TestingConfig(Config):
    """Testing configuration"""
    DEBUG = True
    TESTING = True
    
    # Use temporary directory for testing
    UPLOAD_FOLDER = '/tmp/test_uploads'
    
    # Disable CSRF for testing
    WTF_CSRF_ENABLED = False

# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}