from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
from scipy.cluster.vq import kmeans, vq
from PIL import Image
import io
from colorsys import rgb_to_hsv

app = Flask(__name__, static_folder='.')
CORS(app)

def rgb_to_hex(rgb):
    return '#%02x%02x%02x' % tuple(map(int, rgb))

def analyze_mood(colors):
    hsv_colors = [rgb_to_hsv(c[0]/255, c[1]/255, c[2]/255) for c in colors]
    avg_hue = np.mean([h for h, _, _ in hsv_colors])
    avg_sat = np.mean([s for _, s, _ in hsv_colors])
    avg_val = np.mean([v for _, _, v in hsv_colors])
    
    if avg_hue < 0.2 or avg_hue > 0.8:
        hue_mood = "passionate"
    elif 0.2 <= avg_hue < 0.4:
        hue_mood = "warm"
    elif 0.4 <= avg_hue < 0.6:
        hue_mood = "calm"
    else:
        hue_mood = "cool"
    
    if avg_sat > 0.6:
        sat_mood = "vibrant"
    else:
        sat_mood = "subtle"
    
    if avg_val > 0.7:
        val_mood = "cheerful"
    elif avg_val < 0.4:
        val_mood = "moody"
    else:
        val_mood = "balanced"
    
    mood = f"{val_mood.capitalize()} {hue_mood}"
    descriptions = {
        "Cheerful passionate": ("Radiant Fire 🔥", "This palette bursts with bold, fiery energy, perfect for daring designs!"),
        "Cheerful warm": ("Sunny Glow ☀️", "Warm and bright, this palette feels like a sunny day full of joy!"),
        "Cheerful calm": ("Fresh Breeze 🌿", "Light and soothing, this palette evokes a peaceful meadow vibe!"),
        "Cheerful cool": ("Icy Sparkle ❄️", "Cool and lively, this palette shimmers like frosty mornings!"),
        "Balanced passionate": ("Bold Harmony 🎨", "A striking yet balanced mix, ideal for vibrant art!"),
        "Balanced warm": ("Cozy Hearth 🕯️", "Warm and inviting, this palette feels like a cozy evening!"),
        "Balanced calm": ("Serene Flow 🌊", "Calm and steady, this palette brings tranquil elegance!"),
        "Balanced cool": ("Mystic Aura 🌙", "Cool and balanced, this palette has a dreamy, mystical vibe!"),
        "Moody passionate": ("Dramatic Flair 🌹", "Deep and intense, this palette screams bold drama!"),
        "Moody warm": ("Autumn Dusk 🍂", "Rich and warm, this palette feels like a moody sunset!"),
        "Moody calm": ("Quiet Storm 🌧️", "Dark and soothing, this palette has a mysterious calm!"),
        "Moody cool": ("Midnight Chill 🌌", "Cool and dark, this palette evokes a starry, serene night!")
    }
    mood_name, description = descriptions.get(mood, ("Unique Vibe ✨", "A one-of-a-kind palette with its own special charm!"))
    return mood_name, description

def extract_palette(image, num_colors=5):
    image = image.resize((150, 150)).convert('RGB')
    img_array = np.array(image)
    pixels = img_array.reshape(-1, 3).astype(float)
    centroids, _ = kmeans(pixels, num_colors)
    codes, _ = vq(pixels, centroids)
    unique_codes, counts = np.unique(codes, return_counts=True)
    sorted_indices = np.argsort(counts)[::-1]
    sorted_centroids = centroids[sorted_indices]
    hex_codes = [rgb_to_hex(color) for color in sorted_centroids]
    return sorted_centroids, hex_codes

def remix_palettes(colors1, colors2, num_colors):
    if len(colors1) < num_colors or len(colors2) < num_colors:
        print("Warning: Not enough colors to remix. Using available colors.")
    mixed_colors = np.mean([colors1[:num_colors], colors2[:num_colors]], axis=0)
    hex_codes = [rgb_to_hex(color) for color in mixed_colors]
    return mixed_colors, hex_codes

@app.route('/', methods=['GET'])
def serve_index():
    return send_from_directory('.', 'index.html')

@app.route('/generate', methods=['POST'])
def generate_palette():
    print("Received request:", request.files)  # Debug print
    if 'image1' not in request.files or request.files['image1'].filename == '':
        return jsonify({"error": "Please upload at least one image"}), 400
    
    num_colors = int(request.form.get('num_colors', 5))
    image_file1 = request.files['image1']
    image1 = Image.open(io.BytesIO(image_file1.read()))
    colors1, hex_codes1 = extract_palette(image1, num_colors)
    mood_name1, mood_desc1 = analyze_mood(colors1)

    if 'image2' in request.files and request.files['image2'].filename != '':
        image_file2 = request.files['image2']
        image2 = Image.open(io.BytesIO(image_file2.read()))
        colors2, hex_codes2 = extract_palette(image2, num_colors)
        mood_name2, mood_desc2 = analyze_mood(colors2)
        colors_remix, hex_codes_remix = remix_palettes(colors1, colors2, num_colors)
        mood_name_remix, mood_desc_remix = analyze_mood(colors_remix)
        return jsonify({
            "original": {"hex_codes": hex_codes1, "mood": mood_name1, "description": mood_desc1},
            "second": {"hex_codes": hex_codes2, "mood": mood_name2, "description": mood_desc2},
            "remix": {"hex_codes": hex_codes_remix, "mood": mood_name_remix, "description": mood_desc_remix}
        })
    else:
        return jsonify({
            "original": {"hex_codes": hex_codes1, "mood": mood_name1, "description": mood_desc1}
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)