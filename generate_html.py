import os
import json
import base64
from pathlib import Path
from datetime import datetime

def encode_image_to_base64(image_path):
    """Convert image to base64 string"""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding {image_path}: {e}")
        return None

def find_matching_files(directory):
    """Find all sets of matching images and JSON files"""
    comparisons = []
    json_files = list(Path(directory).glob('*_comparison.json'))
    
    for json_file in json_files:
        # Extract base name (without _comparison.json)
        base_name = str(json_file.name).replace('_comparison.json', '')
        
        # Look for corresponding images
        image_patterns = [
            (f"{base_name}.png", f"{base_name}.jpg", f"{base_name}.jpeg"),  # Original image
            (f"{base_name}_gemini.png", f"{base_name}_gemini.jpg"),  # Gemini version
            (f"{base_name}_gpt.png", f"{base_name}_gpt.jpg"),  # GPT version
        ]
        
        # Try to find the images
        original_img = None
        gemini_img = None
        gpt_img = None
        
        for pattern in image_patterns[0]:
            img_path = Path(directory) / pattern
            if img_path.exists():
                original_img = img_path
                break
        
        # For annotated versions, look for them with various naming patterns
        # Check if images have model confidence overlays
        for img_file in Path(directory).glob(f"{base_name}*"):
            if img_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                img_str = str(img_file.name).lower()
                if 'gemini' in img_str or 'confidence' in img_str and 'gemini' in open(json_file).read().lower():
                    gemini_img = img_file
                elif 'gpt' in img_str or 'model confidence' in img_str:
                    gpt_img = img_file
        
        # If we don't have separate model images, use the original for both
        if original_img and not gemini_img:
            gemini_img = original_img
        if original_img and not gpt_img:
            gpt_img = original_img
            
        if json_file.exists() and (gemini_img or gpt_img):
            comparisons.append({
                'json_path': json_file,
                'gemini_image': gemini_img,
                'gpt_image': gpt_img,
                'base_name': base_name
            })
    
    return comparisons

def generate_html(directory, output_file='comparison.html'):
    """Generate HTML file with all comparisons"""
    
    comparisons = find_matching_files(directory)
    
    if not comparisons:
        print("No matching files found!")
        return
    
    # Build comparison data
    comparison_data = []
    
    for comp in comparisons:
        # Read JSON data
        with open(comp['json_path'], 'r') as f:
            json_data = json.load(f)
        
        # Encode images to base64
        gemini_b64 = None
        gpt_b64 = None
        
        if comp['gemini_image']:
            gemini_b64 = encode_image_to_base64(comp['gemini_image'])
        if comp['gpt_image']:
            gpt_b64 = encode_image_to_base64(comp['gpt_image'])
        
        # Extract relevant data from JSON with safe navigation
        gemini_data = json_data.get('gemini') or {}
        gpt_data = json_data.get('gpt4o') or json_data.get('gpt') or {}
        
        # Safe extraction of nested data
        gemini_brands = gemini_data.get('brands') or {}
        gpt_brands = gpt_data.get('brands') or {}
        
        # Get confidence values safely
        gemini_confidence = gemini_brands.get('detection_confidence', 'unknown')
        gpt_confidence = gpt_data.get('model_confidence')
        if gpt_confidence is None:
            gpt_confidence = gpt_brands.get('detection_confidence', 'unknown')
        
        item = {
            'name': comp['base_name'].replace('_', ' ').replace('Screenshot', 'Screenshot'),
            'timestamp': json_data.get('timestamp', datetime.now().isoformat()),
            'gemini': {
                'image_b64': gemini_b64,
                'brands_found': gemini_data.get('brands_found', 0),
                'time_seconds': gemini_data.get('time_seconds', 0),
                'confidence': gemini_confidence
            },
            'gpt': {
                'image_b64': gpt_b64,
                'brands_found': gpt_data.get('brands_found', 0),
                'time_seconds': gpt_data.get('time_seconds', 0),
                'confidence': gpt_confidence
            }
        }
        comparison_data.append(item)
    
    # Generate HTML
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Model Comparison</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f5f5;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        
        h1 {
            text-align: center;
            margin-bottom: 30px;
            color: #333;
        }
        
        .comparison-item {
            background: white;
            border-radius: 8px;
            margin-bottom: 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .comparison-header {
            padding: 15px 20px;
            background: #f8f9fa;
            border-bottom: 1px solid #e0e0e0;
        }
        
        .comparison-header h2 {
            color: #333;
            margin-bottom: 5px;
        }
        
        .timestamp {
            color: #666;
            font-size: 0.9em;
        }
        
        .images-container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2px;
            background: #e0e0e0;
        }
        
        .model-section {
            background: white;
        }
        
        .model-header {
            padding: 12px 15px;
            font-weight: bold;
            color: white;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .model-header.gemini {
            background: #4285f4;
        }
        
        .model-header.gpt {
            background: #10a37f;
        }
        
        .image-wrapper {
            padding: 10px;
            background: #fafafa;
            min-height: 300px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        .image-wrapper img {
            max-width: 100%;
            height: auto;
            display: block;
            border: 1px solid #e0e0e0;
        }
        
        .model-stats {
            padding: 15px;
            background: #f8f9fa;
            border-top: 1px solid #e0e0e0;
        }
        
        .stat-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        }
        
        .stat-label {
            color: #666;
        }
        
        .stat-value {
            font-weight: 600;
            color: #333;
        }
        
        .brands-found {
            color: #10a37f;
        }
        
        .time-taken {
            color: #f59e0b;
        }
        
        @media (max-width: 768px) {
            .images-container {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>AI Brand Detection Model Comparison</h1>
        <div id="comparisons">
'''
    
    # Add each comparison
    for data in comparison_data:
        # Format confidence
        def format_confidence(conf):
            if isinstance(conf, (int, float)):
                return f"{(conf * 100):.1f}%"
            return str(conf)
        
        gemini_img_tag = f'<img src="data:image/png;base64,{data["gemini"]["image_b64"]}" alt="Gemini analysis">' if data["gemini"]["image_b64"] else '<div style="padding: 50px; color: #999;">No image</div>'
        gpt_img_tag = f'<img src="data:image/png;base64,{data["gpt"]["image_b64"]}" alt="GPT analysis">' if data["gpt"]["image_b64"] else '<div style="padding: 50px; color: #999;">No image</div>'
        
        html_content += f'''
            <div class="comparison-item">
                <div class="comparison-header">
                    <h2>{data['name']}</h2>
                    <div class="timestamp">Analyzed: {data['timestamp']}</div>
                </div>
                <div class="images-container">
                    <div class="model-section">
                        <div class="model-header gemini">
                            <span>Gemini</span>
                            <span>{format_confidence(data['gemini']['confidence'])}</span>
                        </div>
                        <div class="image-wrapper">
                            {gemini_img_tag}
                        </div>
                        <div class="model-stats">
                            <div class="stat-row">
                                <span class="stat-label">Brands Found:</span>
                                <span class="stat-value brands-found">{data['gemini']['brands_found']}</span>
                            </div>
                            <div class="stat-row">
                                <span class="stat-label">Processing Time:</span>
                                <span class="stat-value time-taken">{data['gemini']['time_seconds']:.3f}s</span>
                            </div>
                        </div>
                    </div>
                    
                    <div class="model-section">
                        <div class="model-header gpt">
                            <span>GPT-4 Vision</span>
                            <span>{format_confidence(data['gpt']['confidence'])}</span>
                        </div>
                        <div class="image-wrapper">
                            {gpt_img_tag}
                        </div>
                        <div class="model-stats">
                            <div class="stat-row">
                                <span class="stat-label">Brands Found:</span>
                                <span class="stat-value brands-found">{data['gpt']['brands_found']}</span>
                            </div>
                            <div class="stat-row">
                                <span class="stat-label">Processing Time:</span>
                                <span class="stat-value time-taken">{data['gpt']['time_seconds']:.3f}s</span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
'''
    
    html_content += '''
        </div>
    </div>
</body>
</html>'''
    
    # Write HTML file
    output_path = Path(directory) / output_file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"HTML file generated: {output_path}")
    print(f"Found and processed {len(comparison_data)} comparisons")
    
    return output_path

# Usage example
if __name__ == "__main__":
    # Set your directory path here
    directory_path = "."  # Current directory, change to your path
    
    # Generate the HTML
    output = generate_html(directory_path, "image_comparisons.html")
    
    print(f"\nOpen {output} in your browser to view the comparisons")
