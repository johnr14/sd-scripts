# Extract T5 text encoder from FLUX model
import argparse
import os
import torch
from safetensors.torch import save_file
from safetensors import safe_open

# Add the parent directory to the Python path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from library.utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)


def extract_t5_from_flux(flux_model_path, output_path, mem_eff_safe_open=False):
    """
    Extract T5 text encoder weights from FLUX model
    """
    logger.info(f"Extracting T5 from FLUX model: {flux_model_path}")
    
    # Identify T5-specific keys in FLUX model
    t5_keys = []
    t5_weights = {}
    
    if mem_eff_safe_open:
        from library.safetensors_utils import MemoryEfficientSafeOpen
        open_fn = lambda fn: MemoryEfficientSafeOpen(fn)
    else:
        open_fn = lambda fn: safe_open(fn, framework="pt")
    
    with open_fn(flux_model_path) as f:
        # Get all keys and filter for T5-related weights
        all_keys = list(f.keys())
        
        # T5 weights typically have patterns like:
        # - text_encoder.* (for T5 in FLUX)
        # - t5.*
        # - encoder.* (contextual for T5)
        for key in all_keys:
            if any(pattern in key for pattern in ['text_encoder', 't5', 'encoder.']):
                if 'text_encoder' in key or 't5' in key or 'encoder.' in key:
                    t5_keys.append(key)
                    t5_weights[key] = f.get_tensor(key)
                    logger.debug(f"Found T5 weight: {key}")
    
    logger.info(f"Found {len(t5_keys)} T5 weights")
    
    if not t5_keys:
        logger.warning("No T5 weights found in the FLUX model!")
        return False
    
    # Create metadata
    metadata = {
        "ss_model_type": "t5_text_encoder",
        "ss_source_model": os.path.basename(flux_model_path),
        "ss_extracted_from_flux": "true",
    }
    
    # Save T5 weights
    logger.info(f"Saving T5 weights to: {output_path}")
    save_file(t5_weights, output_path, metadata=metadata)
    
    logger.info(f"Successfully extracted T5 model with {len(t5_keys)} parameters")
    return True


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract T5 text encoder from FLUX model")
    
    parser.add_argument(
        "--flux_model",
        type=str,
        required=True,
        help="Path to FLUX model safetensors file"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for T5 model safetensors file"
    )
    
    parser.add_argument(
        "--mem_eff_safe_open",
        action="store_true",
        help="Use memory efficient safe_open for large models"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    return parser


def main():
    parser = setup_parser()
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check if input file exists
    if not os.path.exists(args.flux_model):
        logger.error(f"FLUX model not found: {args.flux_model}")
        return
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Extract T5
    success = extract_t5_from_flux(args.flux_model, args.output, args.mem_eff_safe_open)
    
    if success:
        logger.info("T5 extraction completed successfully!")
    else:
        logger.error("T5 extraction failed!")


if __name__ == "__main__":
    main()
