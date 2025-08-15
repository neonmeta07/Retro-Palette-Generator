import sys
import numpy as np
from scipy.cluster.vq import kmeans, vq
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from colorsys import rgb_to_hsv
from matplotlib.animation import FuncAnimation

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

def extract_palette(image_path, num_colors=5):
    try:
        image = Image.open(image_path).convert('RGB')
    except FileNotFoundError:
        print(f"Error: Image file '{image_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading image: {e}")
        sys.exit(1)
    if num_colors < 1:
        print("Error: Number of colors must be at least 1.")
        sys.exit(1)
    image = image.resize((150, 150))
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

def update(frame, colors1, colors2, rects, num_colors):
    t = frame / 100  # Animation progress (0 to 1)
    for i in range(num_colors):
        if i < len(colors1) and i < len(colors2):
            r = colors1[i][0] * (1 - t) + colors2[i][0] * t
            g = colors1[i][1] * (1 - t) + colors2[i][1] * t
            b = colors1[i][2] * (1 - t) + colors2[i][2] * t
            rects[i].set_facecolor([r/255, g/255, b/255, 1])
    return rects

def visualize_swatches(colors1, hex_codes1, mood_name1, mood_desc1, colors2, hex_codes2, mood_name2, mood_desc2):
    num_colors1 = len(colors1)
    num_colors2 = len(colors2)
    fig, ax = plt.subplots(1, 1, figsize=(max(num_colors1, num_colors2) * 1.5 + 6, 3))
    ax.axis('off')
    
    rects = []
    for i in range(max(num_colors1, num_colors2)):
        if i < num_colors1:
            color = colors1[i] / 255
        else:
            color = [0, 0, 0, 0]  # Transparent if no match
        rect = patches.Rectangle((i, 1), 1, 1, linewidth=1, edgecolor='none', facecolor=color)
        ax.add_patch(rect)
        rects.append(rect)
        if i < num_colors1:
            ax.text(i + 0.5, 0.8, hex_codes1[i], ha='center', va='center', fontsize=10)
    
    ax.text(num_colors1 + 0.5, 1.5, f"{mood_name1}\n{mood_desc1}", 
            ha='left', va='center', fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
    
    if colors2 is not None and hex_codes2 is not None:
        for i in range(max(num_colors1, num_colors2)):
            if i < num_colors2:
                color = colors2[i] / 255
            else:
                color = [0, 0, 0, 0]  # Transparent if no match
            rect = patches.Rectangle((i, 0), 1, 1, linewidth=1, edgecolor='none', facecolor=color)
            ax.add_patch(rect)
            rects.append(rect)
            if i < num_colors2:
                ax.text(i + 0.5, -0.2, hex_codes2[i], ha='center', va='center', fontsize=10)
        
        ax.text(num_colors2 + 0.5, 0.5, f"{mood_name2}\n{mood_desc2}", 
                ha='left', va='center', fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
    
    ax.set_xlim(0, max(num_colors1, num_colors2) + 3)
    ax.set_ylim(-1, 2.5)
    
    ani = FuncAnimation(fig, update, frames=100, fargs=(colors1, colors2, rects, max(num_colors1, num_colors2)),
                        interval=20, blit=True, repeat=True)
    plt.savefig('palette_output.png', bbox_inches='tight')
    plt.show()

def export_palette(hex_codes, filename='palette.css'):
    with open(filename, 'w') as f:
        f.write(":root {\n")
        for i, hex_code in enumerate(hex_codes):
            f.write(f"  --color-{i}: {hex_code};\n")
        f.write("}")
    print(f"Palette exported to {filename}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python palette_generator.py <image_path1> [image_path2] [num_colors]")
        sys.exit(1)
    
    image_path1 = sys.argv[1]
    image_path2 = sys.argv[2] if len(sys.argv) > 2 else None
    num_colors = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    print(f"Processing image: {image_path1} for {num_colors} colors...")
    
    colors1, hex_codes1 = extract_palette(image_path1, num_colors)
    mood_name1, mood_desc1 = analyze_mood(colors1)
    print("Original Palette HEX codes (sorted by dominance):")
    for hex_code in hex_codes1:
        print(hex_code)
    print(f"\nOriginal Palette Mood: {mood_name1}")
    print(f"Description: {mood_desc1}")
    
    if image_path2:
        print(f"\nProcessing second image: {image_path2} for {num_colors} colors...")
        colors2, hex_codes2 = extract_palette(image_path2, num_colors)
        mood_name2, mood_desc2 = analyze_mood(colors2)
        print("Second Palette HEX codes (sorted by dominance):")
        for hex_code in hex_codes2:
            print(hex_code)
        print(f"\nSecond Palette Mood: {mood_name2}")
        print(f"Description: {mood_desc2}")
        
        colors_remix, hex_codes_remix = remix_palettes(colors1, colors2, num_colors)
        mood_name_remix, mood_desc_remix = analyze_mood(colors_remix)
        print(f"\nRemixed Palette HEX codes:")
        for hex_code in hex_codes_remix:
            print(hex_code)
        print(f"\nRemixed Palette Mood: {mood_name_remix}")
        print(f"Description: {mood_desc_remix}")
        export_palette(hex_codes_remix)
    else:
        colors_remix, hex_codes_remix = None, None
        mood_name_remix, mood_desc_remix = None, None
    
    print("\nVisualizing swatches...")
    visualize_swatches(colors1, hex_codes1, mood_name1, mood_desc1, colors_remix, hex_codes_remix, mood_name_remix, mood_desc_remix)