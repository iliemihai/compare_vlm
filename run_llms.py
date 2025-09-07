import os
import json
import requests
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
import base64
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import pandas as pd
from datetime import datetime

# Configure APIs
GEMINI_API_KEY = "AIzaSyBHrzypdLAEt6ewtZEtaRe6CjATVu3pvWA"
OPENAI_API_KEY = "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"  # ADD YOUR OPENAI KEY HERE

# Gemini config
GEMINI_MODEL = "gemini-2.5-flash-image-preview"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

# OpenAI config
OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"
GPT_MODEL = "gpt-4o"  # Using gpt-4o as requested

# YOUR ORIGINAL GEMINI FUNCTION - KEPT EXACTLY AS IS
def detect_brands_with_logprobs(image_path, detection_mode='balanced', analyze_confidence=False):
    """
    Complete pipeline: detect brands + visualize bounding boxes + analyze log probabilities

    Args:
        image_path: Path to the image file
        detection_mode: 'strict', 'balanced', or 'sensitive'
        analyze_confidence: Whether to analyze detection confidence using logprobs
    """

    # Step 1: Load and prepare image
    print("Loading image...")
    image = Image.open(image_path)
    original_image = image.copy()

    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Get image dimensions
    img_width, img_height = image.size
    print(f"Image dimensions: {img_width} x {img_height}")

    # Step 2: Prepare for API call
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=95)
    image_data = buffer.getvalue()
    image_b64 = base64.b64encode(image_data).decode()

    # Step 3: Brand detection prompt with structured output
    prompt = f"""
    Analyze this image to detect ALL brands, logos identifiers.
    Image dimensions: {img_width} x {img_height} pixels.

    DETECTION GUIDELINES:

    1. WHAT TO DETECT (Include ALL of these):
       - Company logos (even partial or stylized)
       - Brand names (text or wordmarks)
       - Product brand labels
       - App icons that represent companies
       - Store/restaurant signage
       - Branded packaging or products
       - Corporate symbols or emblems
       - Social media platform logos
       - Software/tech company identifiers
       - Automotive brand badges
       - Fashion/clothing brand labels
       - Any trademarked symbols (®, ™)

    2. DETECTION THRESHOLD:
       - Confidence > 0.3: Include if partially visible or blurry
       - Confidence > 0.5: Include if mostly clear
       - Confidence > 0.7: Include if completely clear and unmistakable
       - Set confidence to 0.0 if you're unsure but think it might be a brand

    3. BOUNDING BOX RULES:
       - x, y: Top-left corner coordinates (in pixels)
       - width, height: Size of the bounding box (in pixels)
       - Make boxes tight around the brand element
       - If logo and text are together, create one box encompassing both
       - If they're separated, create separate boxes

    4. OUTPUT FORMAT:
       Return ONLY valid JSON with this exact structure:
       {{
           "brands": [
               {{
                   "name": "Brand Name (e.g., Nike, Apple, McDonald's)",
                   "confidence": 0.0 to 1.0,
                   "bounding_box": {{
                       "x": integer (left edge, 0 to {img_width}),
                       "y": integer (top edge, 0 to {img_height}),
                       "width": integer (box width in pixels),
                       "height": integer (box height in pixels)
                   }},
                   "type": "logo|text|icon|badge|sign|package|watermark",
                   "visibility": "clear|partial|blurry",
                   "description": "Brief description of what you see"
               }}
           ],
           "image_dimensions": {{"width": {img_width}, "height": {img_height}}},
           "total_brands_found": integer,
           "detection_confidence": "high|medium|low",
           "analysis_notes": "Any relevant observations about the image"
       }}

    5. IMPORTANT RULES:
       - Detect EVERYTHING that could be a brand, even if uncertain
       - Include small or partially visible brands
       - Don't skip brands just because they're common (Google, Microsoft, etc.)
       - If you see text that MIGHT be a brand name, include it with lower confidence
       - Multiple instances of the same brand = multiple entries
       - Empty array only if ABSOLUTELY no brands visible

    Mode: {detection_mode.upper()}
    {"- Focus on finding all legitimate brands without false positives" if detection_mode == 'sensitive' else ""}
    {"- Only include brands you're absolutely certain about" if detection_mode == 'strict' else ""}
    {"- Balance between catching real brands and avoiding false positives" if detection_mode == 'balanced' else ""}

    Examples of what IS a brand:
    ✓ "Google" (tech company)
    ✓ "Nike" with swoosh logo
    ✓ "Microsoft Word" (software product)
    ✓ Apple logo
    ✓ "Coca-Cola" on a bottle

    Examples of what is NOT a brand:
    ✗ "Introduction" (document heading)
    ✗ "Sales Report 2024" (document title)
    ✗ "Welcome" (generic text)
    ✗ "Chapter 1" (book/document structure)
    ✗ "Our Services" (website navigation)

    Analyze the ENTIRE image but ONLY report actual commercial brands.
    """

    # Step 4: API call with logprobs enabled using the gemini-2.5-flash-image-preview endpoint
    print(f"Detecting brands (mode: {detection_mode}) with confidence analysis...")
    print(f"Using model: {GEMINI_MODEL}")

    # Build request payload
    parts = [
        {"text": prompt},
        {
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": image_b64
            }
        }
    ]

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.2,  # Lower temperature for more consistent results
            "topP": 0.8,
            "topK": 40,
            "maxOutputTokens": 4096
        }
    }

    # Add logprobs if requested
    if analyze_confidence:
        payload["generationConfig"]["responseLogprobs"] = True
        payload["generationConfig"]["logprobs"] = 5  # Get top 5 alternatives for each token

    headers = {
        'x-goog-api-key': GEMINI_API_KEY,
        'Content-Type': 'application/json',
    }

    try:
        response = requests.post(GEMINI_ENDPOINT, headers=headers, json=payload)
        response.raise_for_status()
        response_data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ API request failed: {e}")
        return None, None, None, None

    # Step 5: Parse response and analyze logprobs
    try:
        # Extract text from response
        response_text = ""
        if "candidates" in response_data and len(response_data["candidates"]) > 0:
            candidate = response_data["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                for part in candidate["content"]["parts"]:
                    if "text" in part:
                        response_text = part["text"].strip()
                        break

        if not response_text:
            print("❌ No text content in response")
            return None, None, None, None

        # Clean response text
        if '```json' in response_text:
            start = response_text.find('```json') + 7
            end = response_text.rfind('```')
            if end > start:
                response_text = response_text[start:end].strip()
        elif '```' in response_text:
            response_text = response_text.replace('```', '').strip()

        brands_data = json.loads(response_text)

        # Validate and clean data
        brands_data = validate_and_clean_results(brands_data, img_width, img_height)

        print("✅ Successfully parsed JSON response")
        print(f"Found {brands_data.get('total_brands_found', 0)} brands")

        # Analyze log probabilities if requested
        logprob_analysis = None
        if analyze_confidence and "candidates" in response_data and len(response_data["candidates"]) > 0:
            candidate = response_data["candidates"][0]
            if "logprobsResult" in candidate:
                logprob_analysis = analyze_detection_logprobs_from_response(candidate)
                print("\n📊 Log Probability Analysis:")
                print_logprob_summary(logprob_analysis)

    except json.JSONDecodeError as e:
        print(f"❌ JSON parsing error: {e}")
        print("Raw response:")
        print(response_text[:500] if response_text else "No response text")
        return None, None, None, None

    # Step 6: Create visualizations
    annotated_image = create_enhanced_visualization(original_image, brands_data, logprob_analysis)
    matplotlib_plot = create_matplotlib_visualization(original_image, brands_data, "GEMINI")

    return brands_data, annotated_image, matplotlib_plot, logprob_analysis

# NEW GPT-4O FUNCTION WITH LOGPROBS
def detect_brands_gpt4o(image_path, detection_mode='balanced', analyze_confidence=False):
    """
    Brand detection using GPT-4o with logprobs support
    """
    
    print("\n" + "="*70)
    print("GPT-4O BRAND DETECTION")
    print("="*70)
    
    # Load and prepare image
    print("Loading image for GPT-4o...")
    image = Image.open(image_path)
    original_image = image.copy()
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_width, img_height = image.size
    print(f"Image dimensions: {img_width} x {img_height}")
    
    # Prepare image data
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=95)
    image_data = buffer.getvalue()
    image_b64 = base64.b64encode(image_data).decode()
    
    # Use same prompt as Gemini
    prompt = f"""
    Analyze this image to detect ALL logos, symbols, or visual elements that could represent brands, organizations, or identities.
    Image dimensions: {img_width} x {img_height} pixels.

    DETECTION GUIDELINES:

    1. INCLUDE:
    - Any logo shapes or symbols (even if placeholder or generic)
    - ANY text that appears in logo position or style
    - Placeholder logos or brand spaces
    - Watermarks or attribution text
    - Design elements that suggest branding (even if generic)

    2. DETECTION THRESHOLD:
       - Confidence > 0.3: Include if partially visible or blurry
       - Confidence > 0.5: Include if mostly clear
       - Confidence > 0.7: Include if completely clear and unmistakable
       - Set confidence to 0.0 if you're unsure but think it might be a brand

    3. BOUNDING BOX RULES:
       - x, y: Top-left corner coordinates (in pixels)
       - width, height: Size of the bounding box (in pixels)
       - Make boxes tight around the brand element
       - If logo and text are together, create one box encompassing both
       - If they're separated, create separate boxes

    4. OUTPUT FORMAT:
       Return ONLY valid JSON with this exact structure:
       {{
           "brands": [
               {{
                   "name": "Brand Name (e.g., Nike, Apple, McDonald's)",
                   "confidence": 0.0 to 1.0,
                   "bounding_box": {{
                       "x": integer (left edge, 0 to {img_width}),
                       "y": integer (top edge, 0 to {img_height}),
                       "width": integer (box width in pixels),
                       "height": integer (box height in pixels)
                   }},
                   "type": "logo|text|icon|badge|sign|package|watermark",
                   "visibility": "clear|partial|blurry",
                   "description": "Brief description of what you see"
               }}
           ],
           "image_dimensions": {{"width": {img_width}, "height": {img_height}}},
           "total_brands_found": integer,
           "detection_confidence": "high|medium|low",
           "analysis_notes": "Any relevant observations about the image"
       }}

    Mode: {detection_mode.upper()}
    
    Analyze the ENTIRE image but ONLY report actual commercial brands.
    Return ONLY the JSON, no other text.
    """
    
    print(f"Detecting brands using GPT-4o (mode: {detection_mode})...")
    print(f"Logprobs analysis: {'Enabled' if analyze_confidence else 'Disabled'}")
    
    # Build GPT payload
    image_url = f"data:image/jpeg;base64,{image_b64}"
    
    payload = {
        "model": GPT_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url,
                            "detail": "high"
                        }
                    }
                ]
            }
        ],
        "temperature": 0.2,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"}
    }
    
    # Add logprobs if requested
    if analyze_confidence:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5
    
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(OPENAI_ENDPOINT, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        response_data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ GPT API request failed: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"Response: {e.response.text}")
        return None, None, None, None
    
    # Parse response
    try:
        response_text = ""
        if "choices" in response_data and len(response_data["choices"]) > 0:
            response_text = response_data["choices"][0]["message"]["content"]
        
        if not response_text:
            print("❌ No text content in GPT response")
            return None, None, None, None
        
        brands_data = json.loads(response_text)
        brands_data = validate_and_clean_results(brands_data, img_width, img_height)
        
        print(f"✅ GPT-4o-mini: Found {brands_data.get('total_brands_found', 0)} brands")
        
        # Analyze GPT logprobs if available
        logprob_analysis = None
        if analyze_confidence and "choices" in response_data and response_data["choices"]:
            choice = response_data["choices"][0]
            if "logprobs" in choice and choice["logprobs"]:
                logprob_analysis = analyze_gpt_logprobs(choice["logprobs"])
                print("\n📊 GPT Log Probability Analysis:")
                print_logprob_summary(logprob_analysis)
        
        # Create visualizations
        annotated_image = create_enhanced_visualization(original_image, brands_data, logprob_analysis)
        matplotlib_plot = create_matplotlib_visualization(original_image, brands_data, "GPT-4o")
        
        return brands_data, annotated_image, matplotlib_plot, logprob_analysis
        
    except Exception as e:
        print(f"❌ GPT parsing error: {e}")
        print(f"Raw response: {response_text[:500] if response_text else 'None'}")
        return None, None, None, None

def analyze_gpt_logprobs(logprobs_data):
    """
    Analyze GPT-4o logprobs
    """
    analysis = {
        "overall_confidence": 0.0,
        "key_decisions": [],
        "uncertainty_points": [],
        "token_analysis": []
    }
    
    if not logprobs_data or "content" not in logprobs_data:
        return analysis
    
    total_logprob = 0.0
    token_count = 0
    
    for token_data in logprobs_data["content"]:
        token = token_data.get("token", "")
        logprob = token_data.get("logprob", 0.0)
        prob = math.exp(logprob)
        
        total_logprob += logprob
        token_count += 1
        
        # Track key decisions
        if any(keyword in token.lower() for keyword in ['brand', 'name', 'confidence']):
            analysis["key_decisions"].append({
                "token": token,
                "probability": prob,
                "log_probability": logprob
            })
        
        # Track uncertainty
        if prob < 0.5 and len(token.strip()) > 0:
            analysis["uncertainty_points"].append({
                "token": token,
                "probability": prob,
                "alternatives": []
            })
            
            # Get alternatives from top_logprobs
            if "top_logprobs" in token_data:
                for alt in token_data["top_logprobs"][:3]:
                    if alt["token"] != token:
                        analysis["uncertainty_points"][-1]["alternatives"].append({
                            "token": alt["token"],
                            "probability": math.exp(alt["logprob"])
                        })
        
        analysis["token_analysis"].append({
            "token": token,
            "probability": prob,
            "log_probability": logprob
        })
    
    if token_count > 0:
        analysis["overall_confidence"] = math.exp(total_logprob / token_count)
    
    return analysis

def compare_gemini_vs_gpt(image_path, detection_mode='balanced'):
    """
    Compare Gemini vs GPT-4o brand detection
    """
    print("\n" + "="*70)
    print("COMPARING GEMINI vs GPT-4O BRAND DETECTION")
    print("="*70)
    
    results = {}
    
    # Test Gemini
    print("\n--- GEMINI DETECTION ---")
    start_time = datetime.now()
    gemini_brands, gemini_img, gemini_plot, gemini_logprobs = detect_brands_with_logprobs(
        image_path, detection_mode, analyze_confidence=False  # Gemini doesn't support logprobs with this model
    )
    gemini_time = (datetime.now() - start_time).total_seconds()
    
    if gemini_brands:
        results['gemini'] = {
            'brands': gemini_brands,
            'time': gemini_time,
            'image': gemini_img,
            'plot': gemini_plot,
            'logprobs': gemini_logprobs
        }
    
    # Test GPT-4o-mini
    print("\n--- GPT-4O DETECTION ---")
    start_time = datetime.now()
    gpt_brands, gpt_img, gpt_plot, gpt_logprobs = detect_brands_gpt4o(
        image_path, detection_mode, analyze_confidence=True  # GPT supports logprobs
    )
    gpt_time = (datetime.now() - start_time).total_seconds()
    
    if gpt_brands:
        results['gpt'] = {
            'brands': gpt_brands,
            'time': gpt_time,
            'image': gpt_img,
            'plot': gpt_plot,
            'logprobs': gpt_logprobs
        }
    
    # Print comparison
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    if 'gemini' in results and 'gpt' in results:
        gemini_data = results['gemini']['brands']
        gpt_data = results['gpt']['brands']
        
        print(f"\n📊 DETECTION STATISTICS:")
        print(f"   Gemini: {len(gemini_data.get('brands', []))} brands in {results['gemini']['time']:.2f}s")
        print(f"   GPT-4o-mini: {len(gpt_data.get('brands', []))} brands in {results['gpt']['time']:.2f}s")
        
        # Compare brand names
        gemini_names = {b['name'].lower() for b in gemini_data.get('brands', [])}
        gpt_names = {b['name'].lower() for b in gpt_data.get('brands', [])}
        
        both = gemini_names & gpt_names
        only_gemini = gemini_names - gpt_names
        only_gpt = gpt_names - gemini_names
        
        print(f"\n🔍 BRAND COMPARISON:")
        print(f"   Both detected: {list(both)}")
        print(f"   Only Gemini: {list(only_gemini)}")
        print(f"   Only GPT: {list(only_gpt)}")
        
        # Logprobs comparison
        if results['gpt'].get('logprobs'):
            print(f"\n📈 GPT-4o-mini Model Confidence: {results['gpt']['logprobs']['overall_confidence']:.2%}")
    
    # Save comparison results
    save_comparison_results(image_path, results)
    
    return results

def save_comparison_results(image_path, results):
    """Save comparison results"""
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    output_dir = "brand_detection_comparison"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save comparison JSON
    comparison_data = {
        "timestamp": datetime.now().isoformat(),
        "image": image_path,
        "gemini": {
            "brands_found": len(results.get('gemini', {}).get('brands', {}).get('brands', [])),
            "time_seconds": results.get('gemini', {}).get('time', 0),
            "brands": results.get('gemini', {}).get('brands', {})
        } if 'gemini' in results else None,
        "gpt4o": {
            "brands_found": len(results.get('gpt', {}).get('brands', {}).get('brands', [])),
            "time_seconds": results.get('gpt', {}).get('time', 0),
            "brands": results.get('gpt', {}).get('brands', {}),
            "model_confidence": results.get('gpt', {}).get('logprobs', {}).get('overall_confidence', 0) if results.get('gpt', {}).get('logprobs') else None
        } if 'gpt' in results else None
    }
    
    json_path = os.path.join(output_dir, f"{base_name}_comparison.json")
    with open(json_path, 'w') as f:
        json.dump(comparison_data, f, indent=2)
    print(f"\n✅ Saved comparison: {json_path}")
    
    # Save visualizations
    if 'gemini' in results and results['gemini']['image']:
        gemini_path = os.path.join(output_dir, f"{base_name}_gemini.png")
        results['gemini']['image'].save(gemini_path)
        print(f"✅ Saved Gemini visualization: {gemini_path}")
    
    if 'gpt' in results and results['gpt']['image']:
        gpt_path = os.path.join(output_dir, f"{base_name}_gpt4o.png")
        results['gpt']['image'].save(gpt_path)
        print(f"✅ Saved GPT-4o-mini visualization: {gpt_path}")

# ALL YOUR ORIGINAL FUNCTIONS - KEPT EXACTLY AS IS
def analyze_detection_logprobs_from_response(candidate):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    if "logprobsResult" not in candidate:
        return None

    logprobs_result = candidate["logprobsResult"]
    analysis = {
        "overall_confidence": 0.0,
        "key_decisions": [],
        "uncertainty_points": [],
        "token_analysis": []
    }

    # Calculate overall confidence (average log probability)
    total_logprob = 0.0
    token_count = 0

    if "chosenCandidates" in logprobs_result:
        chosen_candidates = logprobs_result["chosenCandidates"]
        
        for i, chosen in enumerate(chosen_candidates):
            token = chosen.get("token", "")
            log_prob = chosen.get("logProbability", 0.0)
            prob = math.exp(log_prob)

            total_logprob += log_prob
            token_count += 1

            # Track key decisions (brand names, confidence values, etc.)
            if any(keyword in token.lower() for keyword in ['brand', 'logo', 'confidence', '"name"']):
                analysis["key_decisions"].append({
                    "token": token,
                    "probability": prob,
                    "log_probability": log_prob
                })

            # Track uncertainty (low probability tokens)
            if prob < 0.5 and len(token.strip()) > 0:
                analysis["uncertainty_points"].append({
                    "position": i,
                    "token": token,
                    "probability": prob,
                    "alternatives": []
                })

                # Get alternatives if available
                if "topCandidates" in logprobs_result and i < len(logprobs_result["topCandidates"]):
                    top_candidates = logprobs_result["topCandidates"][i]
                    if "candidates" in top_candidates:
                        for alt in top_candidates["candidates"][:3]:  # Top 3 alternatives
                            if alt.get("token") != token:
                                analysis["uncertainty_points"][-1]["alternatives"].append({
                                    "token": alt.get("token", ""),
                                    "probability": math.exp(alt.get("logProbability", 0.0))
                                })

            # Store token-level analysis for detailed inspection
            analysis["token_analysis"].append({
                "token": token,
                "probability": prob,
                "log_probability": log_prob
            })

    # Calculate overall confidence score
    if token_count > 0:
        analysis["overall_confidence"] = math.exp(total_logprob / token_count)

    # Also check for avgLogprobs if available
    if "avgLogprobs" in candidate:
        analysis["average_logprob_from_api"] = candidate["avgLogprobs"]
        analysis["confidence_from_api"] = math.exp(candidate["avgLogprobs"])

    return analysis

def print_logprob_summary(analysis):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    if not analysis:
        print("No log probability data available")
        return

    print(f"Overall Detection Confidence: {analysis['overall_confidence']:.2%}")
    
    if "confidence_from_api" in analysis:
        print(f"API-reported Confidence: {analysis['confidence_from_api']:.2%}")

    if analysis["key_decisions"]:
        print("\n🔑 Key Decision Points:")
        for decision in analysis["key_decisions"][:5]:  # Show top 5
            print(f"  - Token: '{decision['token']}' | Confidence: {decision['probability']:.2%}")

    if analysis["uncertainty_points"]:
        print(f"\n⚠️ Uncertainty Points ({len(analysis['uncertainty_points'])} found):")
        for point in analysis["uncertainty_points"][:3]:  # Show top 3
            print(f"  - Token: '{point['token']}' | Confidence: {point['probability']:.2%}")
            if point["alternatives"]:
                print("    Alternatives considered:")
                for alt in point["alternatives"]:
                    print(f"      • '{alt['token']}': {alt['probability']:.2%}")

def create_confidence_report(brands_data, logprob_analysis):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    report = {
        "summary": {
            "total_brands": brands_data.get("total_brands_found", 0),
            "high_confidence_brands": 0,
            "medium_confidence_brands": 0,
            "low_confidence_brands": 0,
            "model_confidence": 0.0
        },
        "brand_details": [],
        "recommendations": []
    }

    # Categorize brands by confidence
    for brand in brands_data.get("brands", []):
        conf = brand.get("confidence", 0)
        if conf >= 0.8:
            report["summary"]["high_confidence_brands"] += 1
        elif conf >= 0.5:
            report["summary"]["medium_confidence_brands"] += 1
        else:
            report["summary"]["low_confidence_brands"] += 1

        report["brand_details"].append({
            "name": brand.get("name"),
            "confidence": conf,
            "type": brand.get("type"),
            "visibility": brand.get("visibility")
        })

    # Add model confidence from logprobs
    if logprob_analysis:
        report["summary"]["model_confidence"] = logprob_analysis.get("overall_confidence", 0)

        # Generate recommendations based on confidence
        if report["summary"]["model_confidence"] < 0.5:
            report["recommendations"].append(
                "Model confidence is low. Consider re-running with better image quality or different detection mode."
            )

        if len(logprob_analysis.get("uncertainty_points", [])) > 10:
            report["recommendations"].append(
                "High uncertainty detected. Results may benefit from human review."
            )

    if report["summary"]["low_confidence_brands"] > report["summary"]["high_confidence_brands"]:
        report["recommendations"].append(
            "Many low-confidence detections. Consider using 'strict' mode for cleaner results."
        )

    return report

def validate_and_clean_results(brands_data, img_width, img_height):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    if not brands_data or 'brands' not in brands_data:
        return {
            "brands": [],
            "image_dimensions": {"width": img_width, "height": img_height},
            "total_brands_found": 0,
            "detection_confidence": "low"
        }

    cleaned_brands = []

    for brand in brands_data.get('brands', []):
        # Validate bounding box
        bbox = brand.get('bounding_box', {})
        x = max(0, min(bbox.get('x', 0), img_width))
        y = max(0, min(bbox.get('y', 0), img_height))
        w = max(1, min(bbox.get('width', 1), img_width - x))
        h = max(1, min(bbox.get('height', 1), img_height - y))

        # Update with validated values
        brand['bounding_box'] = {
            'x': int(x),
            'y': int(y),
            'width': int(w),
            'height': int(h)
        }

        # Ensure required fields
        brand['name'] = brand.get('name', 'Unknown Brand')
        brand['confidence'] = max(0.0, min(1.0, brand.get('confidence', 0.5)))
        brand['type'] = brand.get('type', 'unknown')
        brand['visibility'] = brand.get('visibility', 'unknown')

        cleaned_brands.append(brand)

    brands_data['brands'] = cleaned_brands
    brands_data['total_brands_found'] = len(cleaned_brands)

    return brands_data

def create_enhanced_visualization(image, brands_data, logprob_analysis):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    viz_image = image.copy()
    draw = ImageDraw.Draw(viz_image)

    # Try to load a better font
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
        small_font = font

    # Add overall confidence indicator if available
    if logprob_analysis:
        model_conf = logprob_analysis.get("overall_confidence", 0)
        conf_color = 'green' if model_conf > 0.7 else 'yellow' if model_conf > 0.4 else 'red'
        draw.rectangle([10, 10, 250, 40], fill='white', outline=conf_color, width=2)
        draw.text((15, 15), f"Model Confidence: {model_conf:.1%}",
                 fill=conf_color, font=small_font)

    # Colors for different confidence levels
    def get_color(confidence):
        if confidence >= 0.8:
            return 'green'
        elif confidence >= 0.6:
            return 'yellow'
        elif confidence >= 0.4:
            return 'orange'
        else:
            return 'red'

    for i, brand in enumerate(brands_data.get('brands', [])):
        bbox = brand['bounding_box']
        x, y = bbox['x'], bbox['y']
        w, h = bbox['width'], bbox['height']

        # Select color based on confidence
        color = get_color(brand['confidence'])

        # Draw bounding box with thicker lines for better visibility
        for offset in range(3):
            draw.rectangle([x-offset, y-offset, x+w+offset, y+h+offset],
                         outline=color, width=1)

        # Prepare label
        label = f"{brand['name']}"
        conf_text = f"{brand['confidence']:.2f}"
        type_text = f"[{brand.get('type', 'unknown')}]"

        # Draw label with background
        label_y = y - 25 if y > 25 else y + h + 5

        # Draw background rectangle
        draw.rectangle([x, label_y, x+200, label_y+22], fill=color, outline='white')

        # Draw text
        draw.text((x+3, label_y+2), label, fill='white', font=small_font)
        draw.text((x+3, label_y+11), f"{conf_text} {type_text}",
                 fill='white', font=small_font)

    return viz_image

def create_matplotlib_visualization(image, brands_data, model_name):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.imshow(image)

    # Color map for confidence levels
    def get_color(confidence):
        if confidence >= 0.8:
            return 'green'
        elif confidence >= 0.6:
            return 'yellow'
        elif confidence >= 0.4:
            return 'orange'
        else:
            return 'red'

    for i, brand in enumerate(brands_data.get('brands', [])):
        bbox = brand['bounding_box']
        x, y = bbox['x'], bbox['y']
        w, h = bbox['width'], bbox['height']

        # Select color based on confidence
        color = get_color(brand['confidence'])

        # Create rectangle patch
        rect = patches.Rectangle((x, y), w, h, linewidth=3,
                               edgecolor=color, facecolor='none')
        ax.add_patch(rect)

        # Add label with better formatting
        label = f"{brand['name']}\n{brand['confidence']:.2f} | {brand.get('type', 'unknown')}"
        label_y = y - 10 if y > 50 else y + h + 10

        ax.text(x, label_y, label, color=color, fontsize=10,
                fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.9, edgecolor=color))

    # Add title and stats
    total = brands_data.get('total_brands_found', 0)
    title = f'Brand Detection Results - Model {model_name} - {total} brands found'
    ax.set_title(title, fontsize=16, fontweight='bold')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', label='High (≥0.8)'),
        Patch(facecolor='yellow', label='Medium (0.6-0.8)'),
        Patch(facecolor='orange', label='Low (0.4-0.6)'),
        Patch(facecolor='red', label='Very Low (<0.4)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', title='Confidence')

    ax.axis('off')
    plt.tight_layout()

    return fig

def save_results_with_analysis(image_path, brands_data, annotated_image, matplotlib_plot, logprob_analysis):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    # Create output directory
    output_dir = "brand_detection_results"
    os.makedirs(output_dir, exist_ok=True)

    # Save JSON results
    json_path = os.path.join(output_dir, f"{base_name}_brands.json")
    with open(json_path, 'w') as f:
        json.dump(brands_data, f, indent=2)
    print(f"✅ Saved JSON results: {json_path}")

    # Save confidence report if available
    if logprob_analysis:
        confidence_report = create_confidence_report(brands_data, logprob_analysis)
        report_path = os.path.join(output_dir, f"{base_name}_confidence_report.json")
        with open(report_path, 'w') as f:
            json.dump(confidence_report, f, indent=2)
        print(f"✅ Saved confidence report: {report_path}")

    # Save annotated image
    pil_path = os.path.join(output_dir, f"{base_name}_annotated.png")
    annotated_image.save(pil_path, quality=95)
    print(f"✅ Saved PIL visualization: {pil_path}")

    # Save matplotlib plot
    plot_path = os.path.join(output_dir, f"{base_name}_matplotlib.png")
    matplotlib_plot.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved matplotlib plot: {plot_path}")

    return json_path, pil_path, plot_path

def print_detection_summary_with_confidence(brands_data, logprob_analysis):
    """YOUR ORIGINAL FUNCTION - UNCHANGED"""
    print("\n" + "="*70)
    print("🎯 BRAND DETECTION SUMMARY WITH CONFIDENCE ANALYSIS")
    print("="*70)

    if logprob_analysis:
        print(f"\n🤖 Model Confidence Score: {logprob_analysis['overall_confidence']:.2%}")
        if "confidence_from_api" in analysis:
            print(f"🤖 API-reported Confidence: {logprob_analysis['confidence_from_api']:.2%}")
        uncertainty_count = len(logprob_analysis.get('uncertainty_points', []))
        if uncertainty_count > 0:
            print(f"⚠️  Uncertainty Points: {uncertainty_count}")

    if not brands_data or not brands_data.get('brands'):
        print("❌ No brands detected")
        return

    # Group by confidence levels
    high_conf = [b for b in brands_data['brands'] if b['confidence'] >= 0.8]
    med_conf = [b for b in brands_data['brands'] if 0.6 <= b['confidence'] < 0.8]
    low_conf = [b for b in brands_data['brands'] if b['confidence'] < 0.6]

    print(f"\n📊 Detection Statistics:")
    print(f"   Total brands found: {brands_data['total_brands_found']}")
    print(f"   • High confidence (≥0.8): {len(high_conf)} brands")
    print(f"   • Medium confidence (0.6-0.8): {len(med_conf)} brands")
    print(f"   • Low confidence (<0.6): {len(low_conf)} brands")

    print("\n📍 Detected Brands:")

    # Create a DataFrame for better display
    brand_list = []
    for brand in brands_data['brands']:
        conf_indicator = "🟢" if brand['confidence'] >= 0.8 else "🟡" if brand['confidence'] >= 0.6 else "🔴"
        brand_list.append({
            "Status": conf_indicator,
            "Brand": brand['name'],
            "Confidence": f"{brand['confidence']:.2%}",
            "Type": brand['type'],
            "Visibility": brand.get('visibility', 'unknown'),
            "Location": f"({brand['bounding_box']['x']}, {brand['bounding_box']['y']})"
        })

    if brand_list:
        df = pd.DataFrame(brand_list)
        print(df.to_string(index=False))

    if brands_data.get('analysis_notes'):
        print(f"\n📝 Analysis Notes: {brands_data['analysis_notes']}")

    # Provide recommendations
    print("\n💡 Recommendations:")
    if logprob_analysis and logprob_analysis['overall_confidence'] < 0.5:
        print("   • Model confidence is low - consider better image quality")
    if len(low_conf) > len(high_conf):
        print("   • Many low-confidence detections - review manually or use 'strict' mode")
    if len(high_conf) == brands_data['total_brands_found']:
        print("   • All detections are high confidence - results are reliable")

    print("="*70)

def main(image_path, detection_mode='balanced', analyze_confidence=False):
    """YOUR ORIGINAL MAIN FUNCTION - UNCHANGED"""
    print(f"🚀 Starting enhanced brand detection for: {image_path}")
    print(f"📊 Detection mode: {detection_mode}")
    print(f"🔬 Confidence analysis: {'Enabled' if analyze_confidence else 'Disabled'}")

    # Check if file exists
    if not os.path.exists(image_path):
        print(f"❌ Error: File not found: {image_path}")
        return None

    # Run detection with logprobs
    brands_data, annotated_image, matplotlib_plot, logprob_analysis = detect_brands_with_logprobs(
        image_path, detection_mode, analyze_confidence)

    if brands_data is None:
        print("❌ Detection failed")
        return None

    # Print enhanced summary
    print_detection_summary_with_confidence(brands_data, logprob_analysis)

    # Save results with analysis
    if annotated_image and matplotlib_plot:
        json_path, pil_path, plot_path = save_results_with_analysis(
            image_path, brands_data, annotated_image, matplotlib_plot, logprob_analysis)

    # Display results (if in Jupyter)
    try:
        from IPython.display import display, Image as IPImage
        print("\n📸 Annotated Image:")
        display(IPImage(pil_path))
        print("\n📊 Matplotlib Plot:")
        plt.show()
    except ImportError:
        print("\n💡 Open the saved images to see results!")

    return {
        "brands_data": brands_data,
        "annotated_image": annotated_image,
        "matplotlib_plot": matplotlib_plot,
        "logprob_analysis": logprob_analysis
    }

# ADD THIS NEW FUNCTION TO GENERATE HTML REPORT
def generate_html_comparison_report(all_comparison_results):
    """Generate HTML report with embedded images"""
    
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Brand Detection Comparison - Gemini vs GPT-4O</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1800px;
            margin: 0 auto;
        }
        
        h1 {
            color: white;
            text-align: center;
            margin-bottom: 30px;
            font-size: 2.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        
        .image-comparison {
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        
        .annotated-images-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin: 30px 0;
        }
        
        .annotated-image-container {
            text-align: center;
        }
        
        .model-image-header {
            padding: 10px;
            border-radius: 10px 10px 0 0;
            color: white;
            font-weight: bold;
            font-size: 1.2em;
        }
        
        .gemini-header {
            background: linear-gradient(90deg, #4285F4, #EA4335);
        }
        
        .gpt-header {
            background: linear-gradient(90deg, #10A37F, #1A7F64);
        }
        
        .annotated-image {
            width: 100%;
            height: auto;
            border-radius: 0 0 10px 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .image-name {
            font-size: 1.5em;
            font-weight: bold;
            color: #333;
            text-align: center;
            margin-bottom: 20px;
        }
        
        .brands-list {
            background: white;
            border-radius: 8px;
            padding: 15px;
            max-height: 300px;
            overflow-y: auto;
        }
        
        .brand-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px;
            margin-bottom: 8px;
            background: #f5f5f5;
            border-radius: 6px;
        }
        
        .confidence-badge {
            padding: 4px 10px;
            border-radius: 15px;
            font-size: 0.85em;
            font-weight: bold;
            color: white;
        }
        
        .high-conf { background: #4CAF50; }
        .medium-conf { background: #FFC107; }
        .low-conf { background: #f44336; }
        
        .comparison-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }
        
        .model-results {
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            padding: 20px;
            background: #f9f9f9;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 Brand Detection Analysis: Gemini vs GPT-4O</h1>
"""
    
    # Process each image comparison
    for idx, result in enumerate(all_comparison_results, 1):
        image_path = result.get('image_path', f'Image {idx}')
        image_name = os.path.basename(image_path) if isinstance(image_path, str) else f'Image {idx}'
        
        html_content += f"""
        <div class="image-comparison">
            <div class="image-name">📸 {image_name}</div>
"""
        
        # Add annotated images side by side
        html_content += """
            <div class="annotated-images-grid">
"""
        
        # Gemini annotated image
        if 'gemini' in result and result['gemini'] and result['gemini'].get('image'):
            # Convert PIL image to base64
            buffered = BytesIO()
            result['gemini']['image'].save(buffered, format="JPEG", quality=85)
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            html_content += f"""
                <div class="annotated-image-container">
                    <div class="model-image-header gemini-header">🔷 GEMINI Detection</div>
                    <img src="data:image/jpeg;base64,{img_base64}" class="annotated-image" alt="Gemini detection">
                </div>
"""
        
        # GPT annotated image
        if 'gpt' in result and result['gpt'] and result['gpt'].get('image'):
            # Convert PIL image to base64
            buffered = BytesIO()
            result['gpt']['image'].save(buffered, format="JPEG", quality=85)
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            html_content += f"""
                <div class="annotated-image-container">
                    <div class="model-image-header gpt-header">🟢 GPT-4O Detection</div>
                    <img src="data:image/jpeg;base64,{img_base64}" class="annotated-image" alt="GPT-4O detection">
                </div>
"""
        
        html_content += """
            </div>
"""
        
        # Add detection results below images
        html_content += """
            <div class="comparison-grid">
"""
        
        # Gemini results
        if 'gemini' in result and result['gemini']:
            gemini_brands = result['gemini']['brands'].get('brands', [])
            html_content += f"""
                <div class="model-results">
                    <h3>🔷 GEMINI - {len(gemini_brands)} brands detected</h3>
                    <div class="brands-list">
"""
            for brand in gemini_brands:
                conf = brand.get('confidence', 0)
                conf_class = 'high-conf' if conf >= 0.8 else 'medium-conf' if conf >= 0.5 else 'low-conf'
                html_content += f"""
                        <div class="brand-item">
                            <span>{brand.get('name', 'Unknown')}</span>
                            <span class="confidence-badge {conf_class}">{conf:.0%}</span>
                        </div>
"""
            html_content += """
                    </div>
                </div>
"""
        
        # GPT results
        if 'gpt' in result and result['gpt']:
            gpt_brands = result['gpt']['brands'].get('brands', [])
            html_content += f"""
                <div class="model-results">
                    <h3>🟢 GPT-4O - {len(gpt_brands)} brands detected</h3>
                    <div class="brands-list">
"""
            for brand in gpt_brands:
                conf = brand.get('confidence', 0)
                conf_class = 'high-conf' if conf >= 0.8 else 'medium-conf' if conf >= 0.5 else 'low-conf'
                html_content += f"""
                        <div class="brand-item">
                            <span>{brand.get('name', 'Unknown')}</span>
                            <span class="confidence-badge {conf_class}">{conf:.0%}</span>
                        </div>
"""
            html_content += """
                    </div>
                </div>
"""
        
        html_content += """
            </div>
        </div>
"""
    
    html_content += """
    </div>
</body>
</html>
"""
    
    # Save HTML file
    with open('brand_detection_comparison_report.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("\n✅ HTML report with embedded images saved as 'brand_detection_comparison_report.html'")
    return 'brand_detection_comparison_report.html'


# MAIN EXECUTION
if __name__ == "__main__":
    image_paths = ["Screenshot 2025-09-01 at 23.31.08.png", "Screenshot 2025-09-02 at 00.00.37.png", "Screenshot 2025-09-02 at 00.01.01.png", "Screenshot 2025-09-02 at 00.01.08.png", "Screenshot 2025-09-06 at 13.00.45.png", "Screenshot 2025-09-06 at 13.01.14.png", "Screenshot 2025-09-06 at 13.01.49.png", "Screenshot 2025-09-06 at 13.02.42.png", "Screenshot 2025-09-06 at 13.05.08.png", "Screenshot 2025-09-06 at 13.05.23.png", "Screenshot 2025-09-06 at 15.07.00.png", "Screenshot 2025-09-06 at 15.15.36.png", "Screenshot 2025-09-07 at 13.36.29.png", "Screenshot 2025-09-07 at 13.36.45.png", "Screenshot 2025-09-07 at 13.37.25.png", "Screenshot 2025-09-07 at 13.38.00.png", "Screenshot 2025-09-07 at 13.39.08.png", "Screenshot 2025-09-07 at 13.39.30.png", "Screenshot 2025-09-07 at 13.39.50.png", "Screenshot 2025-09-07 at 13.40.24.png"]

    # Collect all results for HTML report
    all_comparison_results = []
    
    for image_path in image_paths:
        print("\n" + "="*70)
        print("BRAND DETECTION WITH GEMINI AND GPT-4O")
        print("="*70)
        
        # Add your OpenAI API key
        if OPENAI_API_KEY == "your-openai-api-key-here":
            print("\n⚠️ WARNING: Add your OpenAI API key to test GPT-4o-mini")
            print("Running only Gemini detection...")
            
            # Run only Gemini
            results = main(image_path, detection_mode='balanced', analyze_confidence=False)
        else:
            # Run comparison
            try:
                results = compare_gemini_vs_gpt(image_path, detection_mode='balanced')
                # Add to collection for HTML report
                results['image_path'] = image_path
                all_comparison_results.append(results)
                print("\n✅ Comparison completed!")
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
    
    # Generate HTML report after all comparisons
    if all_comparison_results:
        html_file = generate_html_comparison_report(all_comparison_results)
        print(f"\n🎉 FINAL REPORT: Open {html_file} in your browser to see the complete comparison!")
