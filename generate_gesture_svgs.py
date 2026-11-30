"""
Gesture Image Generator for Sign Language Dictionary
Generates clean, vector-based SVG illustrations for all alphabets, numbers, words,
and two-handed gestures, highlighting hand silhouettes, finger postures, and landmark cues.
"""

import os
import math

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "static", "images", "gestures")
os.makedirs(IMG_DIR, exist_ok=True)

# Visual specifications for each sign
# Format: label: { "title": ..., "desc": ..., "type": ... }
SPECS = {
    # Alphabets
    "A": {"type": "fist_thumb_side", "detail": "Thumb rests alongside vertical fist"},
    "B": {"type": "four_up_thumb_in", "detail": "4 fingers straight up, thumb folded"},
    "C": {"type": "c_shape", "detail": "Hand curved like the letter 'C'"},
    "D": {"type": "index_up_circle", "detail": "Index upright, thumb & middle touch"},
    "E": {"type": "claw_down", "detail": "Fingertips curled down onto thumb"},
    "F": {"type": "ok_circle", "detail": "Index & thumb circle, other 3 up"},
    "G": {"type": "point_side", "detail": "Index pointing sideways, thumb parallel"},
    "H": {"type": "two_side", "detail": "Index & middle extended sideways"},
    "I": {"type": "pinky_up", "detail": "Pinky straight up, other fingers folded"},
    "K": {"type": "v_thumb_mid", "detail": "Index up, middle forward, thumb between"},
    "L": {"type": "l_shape", "detail": "Index upright & thumb at 90 degree angle"},
    "M": {"type": "three_over_thumb", "detail": "3 fingers folded over thumb"},
    "N": {"type": "two_over_thumb", "detail": "2 fingers folded over thumb"},
    "O": {"type": "o_circle", "detail": "All fingers curved touching thumb in O"},
    "P": {"type": "k_down", "detail": "K handshape pointed downward"},
    "Q": {"type": "g_down", "detail": "G handshape pointed downward"},
    "R": {"type": "crossed_fingers", "detail": "Index and middle fingers crossed"},
    "S": {"type": "fist_thumb_over", "detail": "Fist with thumb wrapped across front"},
    "T": {"type": "thumb_between", "detail": "Thumb between index and middle"},
    "U": {"type": "two_together", "detail": "Index & middle held straight together"},
    "V": {"type": "v_shape", "detail": "Index & middle in wide V shape"},
    "W": {"type": "w_shape", "detail": "Index, middle, & ring spread upright"},
    "X": {"type": "hook_index", "detail": "Index finger hooked like question mark"},
    "Y": {"type": "shaka", "detail": "Thumb & pinky extended, middle three in"},

    # Numbers
    "0": {"type": "o_circle", "detail": "Fingers forming zero shape"},
    "1": {"type": "index_only", "detail": "Index finger standing straight up"},
    "2": {"type": "v_shape", "detail": "Two fingers extended in V"},
    "3": {"type": "three_up", "detail": "Thumb, index & middle extended"},
    "4": {"type": "four_up", "detail": "Four fingers straight up, thumb in"},
    "5": {"type": "open_palm", "detail": "All five fingers open and spread"},
    "6": {"type": "thumb_pinky", "detail": "Pinky touches thumb, 3 fingers up"},
    "7": {"type": "thumb_ring", "detail": "Ring finger touches thumb, 3 up"},
    "8": {"type": "thumb_middle", "detail": "Middle touches thumb, other 3 up"},
    "9": {"type": "thumb_index", "detail": "Index touches thumb in small circle"},

    # Words
    "HELLO": {"type": "open_palm", "detail": "Open flat palm facing forward (Greeting)"},
    "THANK YOU": {"type": "hand_chin_out", "detail": "Flat palm moving from chin outward"},
    "YES": {"type": "nodding_fist", "detail": "Fist nodding up and down"},
    "NO": {"type": "snap_fingers", "detail": "Index & middle snap down on thumb"},
    "HELP": {"type": "two_hand_help", "detail": "Thumbs-up fist on flat base palm"},
    "PLEASE": {"type": "circle_chest", "detail": "Open flat palm over chest in circle"},
    "I LOVE YOU": {"type": "ily_sign", "detail": "Thumb, index & pinky up together"},
    "PEACE": {"type": "v_shape", "detail": "Index & middle spread in victory V"},
    "OKAY": {"type": "ok_circle", "detail": "Index & thumb circle, other 3 up"},
    "STOP": {"type": "chop_palm", "detail": "Vertical palm chop onto horizontal palm"},

    # Two-Handed
    "NAMASTE": {"type": "two_hand_namaste", "detail": "Both flat palms pressed together (Prayer/Please)"},
    "HOUSE": {"type": "two_hand_house", "detail": "Fingertips touching at angle forming roof"},
    "BOOK": {"type": "two_hand_book", "detail": "Both palms open side by side like open pages"},
    "TIME": {"type": "two_hand_time", "detail": "Index finger tapping opposite wrist watch"},
    "CLAP": {"type": "two_hand_clap", "detail": "Both open hands facing together (Applause)"},
}


def build_svg_content(label, spec):
    stype = spec.get("type", "open_palm")
    detail = spec.get("detail", "Standard hand gesture")

    # SVG Canvas: 240 x 240
    # Background, label badge, hand illustration, landmark dots
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" width="100%" height="100%">',
        '  <defs>',
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#f8fafc" />',
        '      <stop offset="100%" stop-color="#e2e8f0" />',
        '    </linearGradient>',
        '    <linearGradient id="handGrad" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#ffedd5" />',
        '      <stop offset="100%" stop-color="#fed7aa" />',
        '    </linearGradient>',
        '    <linearGradient id="handGrad2" x1="0%" y1="0%" x2="0%" y2="100%">',
        '      <stop offset="0%" stop-color="#e0e7ff" />',
        '      <stop offset="100%" stop-color="#c7d2fe" />',
        '    </linearGradient>',
        '    <filter id="shadow" x="-5%" y="-5%" width="115%" height="115%">',
        '      <feDropShadow dx="0" dy="3" stdDeviation="3" flood-opacity="0.12"/>',
        '    </filter>',
        '  </defs>',
        '  <!-- Card Background -->',
        '  <rect width="240" height="240" rx="16" fill="url(#bgGrad)"/>',
        '  <rect x="6" y="6" width="228" height="228" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
    ]

    # Badge in top left
    is_word = len(label) > 2
    font_size = "18" if is_word else "26"
    svg.append(f'  <!-- Label Badge -->')
    svg.append(f'  <rect x="14" y="14" width="{len(label)*11 + 22}" height="36" rx="8" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.5"/>')
    svg.append(f'  <text x="{25 + (len(label)*11)/2}" y="39" font-family="system-ui, -apple-system, sans-serif" font-size="{font_size}" font-weight="800" fill="#2563eb" text-anchor="middle">{label}</text>')

    # Hand Drawing based on gesture type
    svg.append('  <!-- Hand Illustration -->')
    svg.append('  <g filter="url(#shadow)">')

    if stype == "open_palm":  # HELLO, 5, B
        svg.append('    <!-- Wrist -->')
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Palm Base -->')
        svg.append('    <path d="M 80,180 C 70,140 70,120 85,100 C 95,95 145,95 155,100 C 170,120 170,140 160,180 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Thumb -->')
        svg.append('    <path d="M 78,145 C 55,140 50,115 65,110 C 75,107 82,120 82,130 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- 4 Fingers -->')
        svg.append('    <rect x="85" y="45" width="14" height="65" rx="7" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="103" y="38" width="14" height="72" rx="7" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="121" y="42" width="14" height="68" rx="7" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="139" y="55" width="14" height="55" rx="7" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    elif stype in ["v_shape", "PEACE"]:  # V, 2, PEACE
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Palm Fist Base -->')
        svg.append('    <circle cx="120" cy="145" r="35" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Folded Fingers -->')
        svg.append('    <circle cx="138" cy="138" r="9" fill="#fed7aa" stroke="#f97316" stroke-width="1.5"/>')
        svg.append('    <circle cx="145" cy="150" r="8" fill="#fed7aa" stroke="#f97316" stroke-width="1.5"/>')
        svg.append('    <path d="M 95,140 C 95,125 125,130 125,145" stroke="#f97316" stroke-width="2" fill="none"/>')
        svg.append('    <!-- Index Finger (Angled Left) -->')
        svg.append('    <path d="M 108,125 L 85,50 C 82,42 95,38 100,45 L 118,120 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Middle Finger (Angled Right) -->')
        svg.append('    <path d="M 122,120 L 140,45 C 145,38 158,42 155,50 L 132,125 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    elif stype in ["ok_circle", "OKAY", "F"]:  # OKAY, F, 9
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <circle cx="120" cy="145" r="34" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- 3 Fingers Up (Middle, Ring, Pinky) -->')
        svg.append('    <rect x="115" y="42" width="13" height="70" rx="6.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="132" y="48" width="13" height="64" rx="6.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="149" y="60" width="12" height="52" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Thumb & Index Circle -->')
        svg.append('    <circle cx="95" cy="118" r="18" fill="none" stroke="#f97316" stroke-width="5"/>')
        svg.append('    <circle cx="95" cy="118" r="14" fill="#ffffff" />')

    elif stype in ["ily_sign", "I LOVE YOU"]:  # I LOVE YOU
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <circle cx="120" cy="145" r="34" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Folded Middle & Ring -->')
        svg.append('    <circle cx="115" cy="132" r="11" fill="#fed7aa" stroke="#f97316" stroke-width="1.5"/>')
        svg.append('    <circle cx="132" cy="135" r="10" fill="#fed7aa" stroke="#f97316" stroke-width="1.5"/>')
        svg.append('    <!-- Extended Thumb -->')
        svg.append('    <path d="M 90,150 C 65,145 60,120 75,115 C 85,112 95,130 95,140 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Extended Index -->')
        svg.append('    <rect x="95" y="45" width="14" height="68" rx="7" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Extended Pinky -->')
        svg.append('    <rect x="145" y="55" width="13" height="58" rx="6.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    elif stype in ["fist_thumb_side", "fist_thumb_over", "nodding_fist", "YES", "A", "S"]:  # A, S, YES
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="80" y="105" width="80" height="75" rx="20" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Folded Knuckles -->')
        svg.append('    <line x1="88" y1="130" x2="152" y2="130" stroke="#ea580c" stroke-width="2" stroke-linecap="round"/>')
        svg.append('    <line x1="88" y1="150" x2="152" y2="150" stroke="#ea580c" stroke-width="2" stroke-linecap="round"/>')
        svg.append('    <!-- Upright / Side Thumb -->')
        svg.append('    <path d="M 80,145 C 68,135 68,105 80,95 C 88,95 92,120 90,140 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    elif stype in ["two_hand_namaste", "NAMASTE"]:  # Two-Handed NAMASTE
        svg.append('    <!-- Left Palm -->')
        svg.append('    <path d="M 85,190 L 105,190 L 115,70 C 115,62 100,62 98,72 L 80,140 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Right Palm Pressed -->')
        svg.append('    <path d="M 155,190 L 135,190 L 125,70 C 125,62 140,62 142,72 L 160,140 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Center Contact Glow -->')
        svg.append('    <line x1="120" y1="65" x2="120" y2="175" stroke="#3b82f6" stroke-width="3" stroke-linecap="round"/>')
        svg.append('    <text x="120" y="215" font-family="system-ui" font-size="11" font-weight="700" fill="#2563eb" text-anchor="middle">Palms Pressed Together</text>')

    elif stype in ["two_hand_help", "HELP"]:  # Two-Handed HELP
        svg.append('    <!-- Flat Base Hand -->')
        svg.append('    <rect x="50" y="155" width="140" height="25" rx="10" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Thumbs Up Fist on Top -->')
        svg.append('    <rect x="95" y="100" width="50" height="55" rx="12" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Thumb Up -->')
        svg.append('    <path d="M 100,105 C 100,75 118,75 118,105 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <text x="120" y="210" font-family="system-ui" font-size="11" font-weight="700" fill="#2563eb" text-anchor="middle">Fist Upon Flat Palm</text>')

    elif stype in ["two_hand_house", "HOUSE"]:  # Two-Handed HOUSE (Roof)
        svg.append('    <!-- Left Slanted Hand -->')
        svg.append('    <path d="M 50,175 L 115,75 C 118,70 125,78 120,85 L 68,185 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Right Slanted Hand -->')
        svg.append('    <path d="M 190,175 L 125,75 C 122,70 115,78 120,85 L 172,185 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Peak Joint -->')
        svg.append('    <circle cx="120" cy="75" r="6" fill="#3b82f6"/>')
        svg.append('    <text x="120" y="215" font-family="system-ui" font-size="11" font-weight="700" fill="#2563eb" text-anchor="middle">Roof Angle Touch</text>')

    elif stype in ["two_hand_book", "BOOK"]:  # Two-Handed BOOK
        svg.append('    <!-- Left Open Page -->')
        svg.append('    <path d="M 115,170 L 60,160 L 65,95 L 115,100 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Right Open Page -->')
        svg.append('    <path d="M 125,170 L 180,160 L 175,95 L 125,100 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Center Spine -->')
        svg.append('    <line x1="120" y1="95" x2="120" y2="175" stroke="#2563eb" stroke-width="3"/>')
        svg.append('    <text x="120" y="215" font-family="system-ui" font-size="11" font-weight="700" fill="#2563eb" text-anchor="middle">Open Palms Side-by-Side</text>')

    elif stype in ["two_hand_time", "TIME"]:  # Two-Handed TIME
        svg.append('    <!-- Left Arm/Wrist with Watch -->')
        svg.append('    <rect x="50" y="140" width="140" height="35" rx="8" fill="url(#handGrad)" stroke="#64748b" stroke-width="2"/>')
        svg.append('    <rect x="105" y="135" width="30" height="45" rx="6" fill="#0284c7" stroke="#0369a1" stroke-width="2"/>')
        svg.append('    <!-- Right Index Finger Pointing -->')
        svg.append('    <path d="M 120,65 L 120,132" stroke="#ef4444" stroke-width="4" stroke-linecap="round"/>')
        svg.append('    <polygon points="120,135 114,120 126,120" fill="#ef4444"/>')
        svg.append('    <text x="120" y="215" font-family="system-ui" font-size="11" font-weight="700" fill="#2563eb" text-anchor="middle">Index Taps Opposite Wrist</text>')

    elif stype in ["two_hand_clap", "CLAP"]:  # Two-Handed CLAP
        svg.append('    <!-- Left Hand Facing In -->')
        svg.append('    <path d="M 80,175 C 65,150 70,110 95,90 L 110,135 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Right Hand Facing In -->')
        svg.append('    <path d="M 160,175 C 175,150 170,110 145,90 L 130,135 Z" fill="url(#handGrad)" stroke="#2563eb" stroke-width="2"/>')
        svg.append('    <!-- Sound Waves -->')
        svg.append('    <path d="M 115,100 C 110,115 110,130 115,145" stroke="#f59e0b" stroke-width="2.5" fill="none"/>')
        svg.append('    <path d="M 125,100 C 130,115 130,130 125,145" stroke="#f59e0b" stroke-width="2.5" fill="none"/>')

    elif stype in ["l_shape", "L"]:  # L
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <circle cx="120" cy="145" r="32" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Extended Index -->')
        svg.append('    <rect x="105" y="42" width="15" height="75" rx="7.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- Extended Thumb (90 deg) -->')
        svg.append('    <rect x="52" y="135" width="60" height="15" rx="7.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    elif stype in ["pinky_up", "I"]:  # I
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <circle cx="115" cy="145" r="32" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="138" y="55" width="13" height="60" rx="6.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    elif stype in ["c_shape", "C"]:  # C
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <!-- C Arc -->')
        svg.append('    <path d="M 145,85 C 90,85 75,135 145,150" stroke="#f97316" stroke-width="24" stroke-linecap="round" fill="none"/>')
        svg.append('    <path d="M 145,85 C 90,85 75,135 145,150" stroke="#fed7aa" stroke-width="20" stroke-linecap="round" fill="none"/>')

    elif stype in ["shaka", "Y"]:  # Y
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <circle cx="120" cy="145" r="32" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <path d="M 85,150 C 60,145 55,120 70,115 C 80,112 90,130 90,140 Z" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="145" y="65" width="13" height="55" rx="6.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    else:  # Default single hand / number / letter representation
        svg.append('    <rect x="95" y="180" width="50" height="40" rx="6" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <circle cx="120" cy="145" r="35" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="105" y="55" width="15" height="65" rx="7.5" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')
        svg.append('    <rect x="125" y="60" width="14" height="60" rx="7" fill="url(#handGrad)" stroke="#f97316" stroke-width="2"/>')

    svg.append('  </g>')
    svg.append('</svg>')

    return "\n".join(svg)


def generate_all_svgs():
    print(f"Generating gesture SVG illustrations into {IMG_DIR}...")
    count = 0
    for label, spec in SPECS.items():
        filepath = os.path.join(IMG_DIR, f"{label}.svg")
        content = build_svg_content(label, spec)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        count += 1
    print(f"Successfully generated {count} gesture SVG illustrations!")


if __name__ == "__main__":
    generate_all_svgs()
