"""
Realistic Hand Illustration Generator for Sign Language System
Generates anatomically realistic human hands featuring organic finger silhouettes,
knuckle wrinkles, DIP/PIP joint creases, realistic fingernails with lunula,
natural skin gradients with subsurface illumination, and palm creases.
"""

import os
import math

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "static", "images", "gestures")
os.makedirs(IMG_DIR, exist_ok=True)


def get_defs():
    """Generates standard realistic SVG gradients and filters for human skin and lighting."""
    return """
  <defs>
    <!-- Background Gradient -->
    <radialGradient id="bgGrad" cx="50%" cy="40%" r="60%">
      <stop offset="0%" stop-color="#ffffff" />
      <stop offset="85%" stop-color="#f1f5f9" />
      <stop offset="100%" stop-color="#e2e8f0" />
    </radialGradient>

    <!-- Natural Human Skin Tone Gradients -->
    <linearGradient id="skinBase" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ffd5b8" />
      <stop offset="40%" stop-color="#f5ba93" />
      <stop offset="80%" stop-color="#e39d74" />
      <stop offset="100%" stop-color="#cb7e54" />
    </linearGradient>

    <linearGradient id="fingerGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#ffe1cc" />
      <stop offset="30%" stop-color="#f7be99" />
      <stop offset="75%" stop-color="#e8a37b" />
      <stop offset="100%" stop-color="#cf8459" />
    </linearGradient>

    <linearGradient id="shadowSkin" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#d9825b" />
      <stop offset="100%" stop-color="#a8532f" />
    </linearGradient>

    <!-- Fingernail Gradient -->
    <linearGradient id="nailGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#fff1ec" />
      <stop offset="45%" stop-color="#ffd2c2" />
      <stop offset="90%" stop-color="#f3b49f" />
      <stop offset="100%" stop-color="#dc937c" />
    </linearGradient>

    <!-- Soft Drop Shadow for Overlapping Fingers -->
    <filter id="softShadow" x="-10%" y="-10%" width="125%" height="125%">
      <feDropShadow dx="0" dy="4" stdDeviation="4" flood-color="#803418" flood-opacity="0.22"/>
    </filter>
    <filter id="fingerShadow" x="-15%" y="-15%" width="130%" height="130%">
      <feDropShadow dx="2" dy="2" stdDeviation="2.5" flood-color="#5c1f09" flood-opacity="0.25"/>
    </filter>
  </defs>
    """


def draw_realistic_finger(x, y, w, h, angle=0, has_nail=True):
    """
    Draws an organic, contoured finger with anatomical joints, knuckle wrinkles, and fingernail.
    """
    rad = math.radians(angle)
    # Render with SVG transformation if angled
    transform = f'transform="rotate({angle} {x} {y+h})"' if angle != 0 else ''
    
    parts = []
    parts.append(f'<g {transform}>')
    
    # Organic finger contour path (tapers towards tip, slight swell at joints)
    hw = w / 2.0
    x0, y0 = x - hw, y + h
    x1, y1 = x + hw, y + h
    path_d = f"""
      M {x0},{y0}
      C {x - hw - 1},{y + h*0.7} {x - hw - 2},{y + h*0.6} {x - hw - 1.5},{y + h*0.45}
      C {x - hw - 2},{y + h*0.3} {x - hw*0.85},{y + h*0.1} {x - hw*0.6},{y + 8}
      C {x - hw*0.4},{y + 1} {x + hw*0.4},{y + 1} {x + hw*0.6},{y + 8}
      C {x + hw*0.85},{y + h*0.1} {x + hw + 2},{y + h*0.3} {x + hw + 1.5},{y + h*0.45}
      C {x + hw + 2},{y + h*0.6} {x + hw + 1},{y + h*0.7} {x1},{y1}
      Z
    """
    parts.append(f'  <path d="{path_d}" fill="url(#fingerGrad)" stroke="#bd6b44" stroke-width="1.6" filter="url(#fingerShadow)"/>')
    
    # Joint Knuckle Creases (DIP & PIP joints)
    pip_y = y + h * 0.55
    dip_y = y + h * 0.28
    parts.append(f'  <path d="M {x - hw*0.7},{pip_y} Q {x},{pip_y + 2.5} {x + hw*0.7},{pip_y}" stroke="#ad5c35" stroke-width="1.3" fill="none" opacity="0.75" stroke-linecap="round"/>')
    parts.append(f'  <path d="M {x - hw*0.6},{pip_y+4} Q {x},{pip_y + 6} {x + hw*0.6},{pip_y+4}" stroke="#ad5c35" stroke-width="1.0" fill="none" opacity="0.6" stroke-linecap="round"/>')
    parts.append(f'  <path d="M {x - hw*0.6},{dip_y} Q {x},{dip_y + 2} {x + hw*0.6},{dip_y}" stroke="#ad5c35" stroke-width="1.2" fill="none" opacity="0.7" stroke-linecap="round"/>')

    # Fingernail with cuticle and lunula
    if has_nail:
        nail_w = w * 0.62
        nail_h = h * 0.20
        parts.append(f'  <!-- Fingernail -->')
        parts.append(f'  <ellipse cx="{x}" cy="{y + nail_h*0.6 + 3}" rx="{nail_w/2}" ry="{nail_h/2}" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>')
        # Lunula (white crescent)
        parts.append(f'  <path d="M {x - nail_w*0.3},{y + nail_h + 1} Q {x},{y + nail_h - 3} {x + nail_w*0.3},{y + nail_h + 1} Z" fill="#ffffff" opacity="0.55"/>')

    parts.append('</g>')
    return "\n".join(parts)


def draw_curled_finger_pad(x, y, w, h):
    """Draws a realistically curled finger folded into the palm."""
    parts = []
    # Finger fold pad
    parts.append(f'<g filter="url(#fingerShadow)">')
    parts.append(f'  <rect x="{x - w/2}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="url(#fingerGrad)" stroke="#b8633d" stroke-width="1.5"/>')
    # Fold crease
    parts.append(f'  <path d="M {x - w*0.4},{y + h*0.5} Q {x},{y + h*0.65} {x + w*0.4},{y + h*0.5}" stroke="#9e4a25" stroke-width="1.3" fill="none"/>')
    parts.append(f'</g>')
    return "\n".join(parts)


def generate_hand_svg(label, sign_type):
    """Constructs a complete realistic hand SVG for the given sign."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 260" width="100%" height="100%">',
        get_defs(),
        '  <!-- Card Frame -->',
        '  <rect width="260" height="260" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="5" y="5" width="250" height="250" rx="14" fill="#ffffff" fill-opacity="0.85" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'  <!-- Sign Title Badge -->',
        f'  <rect x="14" y="14" width="{len(label)*12 + 26}" height="36" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>',
        f'  <text x="{27 + (len(label)*12)/2}" y="39" font-family="system-ui, -apple-system, sans-serif" font-size="{16 if len(label)>3 else 24}" font-weight="800" fill="#1d4ed8" text-anchor="middle">{label}</text>',
        '  <!-- Realistic Hand Graphics -->',
        '  <g filter="url(#softShadow)">'
    ]

    # Arm / Wrist
    def draw_wrist():
        return '''
        <!-- Wrist / Lower Forearm -->
        <path d="M 100,240 C 100,205 92,190 95,175 L 165,175 C 168,190 160,205 160,240 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <path d="M 108,185 Q 130,192 152,185" stroke="#c06e47" stroke-width="1.2" fill="none" opacity="0.6"/>
        '''

    # Palm Base
    def draw_palm():
        return '''
        <!-- Anatomical Palm Base with Thenar & Hypothenar Eminence -->
        <path d="M 95,178 C 82,150 78,125 90,105 C 105,98 155,98 170,105 C 182,125 178,150 165,178 C 150,183 110,183 95,178 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <!-- Lifeline & Head Creases -->
        <path d="M 100,120 C 110,140 125,160 135,175" stroke="#ba653c" stroke-width="1.4" fill="none" opacity="0.65" stroke-linecap="round"/>
        <path d="M 105,130 C 125,135 145,138 162,132" stroke="#ba653c" stroke-width="1.2" fill="none" opacity="0.55" stroke-linecap="round"/>
        <path d="M 108,142 C 128,148 145,152 165,148" stroke="#ba653c" stroke-width="1.2" fill="none" opacity="0.5" stroke-linecap="round"/>
        '''

    if sign_type == "open_palm":  # HELLO, 5, B, PLEASE
        svg.append(draw_wrist())
        svg.append(draw_palm())
        # 4 extended fingers
        svg.append(draw_realistic_finger(105, 38, 17, 72, angle=-5))   # Index
        svg.append(draw_realistic_finger(126, 26, 17.5, 84, angle=0))   # Middle
        svg.append(draw_realistic_finger(147, 34, 16.5, 76, angle=4))   # Ring
        svg.append(draw_realistic_finger(167, 54, 15, 62, angle=9))     # Pinky
        # Thumb extended outwards
        svg.append('''
        <g transform="rotate(-36 82 145)">
          <path d="M 68,145 C 64,120 70,105 82,90 C 94,88 102,96 100,108 C 98,125 96,145 92,155 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8" filter="url(#fingerShadow)"/>
          <ellipse cx="88" cy="98" rx="6.5" ry="8" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
          <path d="M 80,122 Q 90,125 98,121" stroke="#ad5c35" stroke-width="1.3" fill="none"/>
        </g>
        ''')

    elif sign_type == "v_sign":  # PEACE, V, 2
        svg.append(draw_wrist())
        # Fist Body
        svg.append('''
        <path d="M 95,178 C 84,155 82,130 92,118 C 105,110 155,110 168,118 C 178,130 176,155 165,178 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # Extended V Fingers
        svg.append(draw_realistic_finger(112, 34, 17, 85, angle=-12))  # Index (angled left)
        svg.append(draw_realistic_finger(148, 34, 17.5, 85, angle=12))  # Middle (angled right)
        # Ring and Pinky curled in front
        svg.append(draw_curled_finger_pad(142, 128, 22, 18))
        svg.append(draw_curled_finger_pad(158, 138, 20, 17))
        # Thumb folded across ring finger
        svg.append('''
        <g filter="url(#fingerShadow)">
          <path d="M 90,148 C 88,130 102,122 125,124 C 138,126 142,138 136,146 C 122,148 100,154 90,148 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <ellipse cx="132" cy="134" rx="6" ry="7" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        </g>
        ''')

    elif sign_type == "fist":  # A, S, YES
        svg.append(draw_wrist())
        svg.append('''
        <!-- Fist Mass -->
        <rect x="92" y="112" width="76" height="68" rx="22" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # 4 curled finger pads
        svg.append(draw_curled_finger_pad(105, 115, 20, 22))
        svg.append(draw_curled_finger_pad(123, 112, 21, 23))
        svg.append(draw_curled_finger_pad(141, 114, 20, 22))
        svg.append(draw_curled_finger_pad(157, 120, 18, 21))
        # Thumb resting upright alongside index
        svg.append('''
        <g filter="url(#fingerShadow)">
          <path d="M 88,155 C 80,142 80,118 86,102 C 94,98 102,104 100,118 C 98,135 98,152 94,162 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <ellipse cx="94" cy="110" rx="5.5" ry="7.5" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
          <path d="M 87,130 Q 94,133 99,129" stroke="#ad5c35" stroke-width="1.2" fill="none"/>
        </g>
        ''')

    elif sign_type == "ok_circle":  # OKAY, F, 9
        svg.append(draw_wrist())
        svg.append(draw_palm())
        # Middle, Ring, Pinky extended upright
        svg.append(draw_realistic_finger(130, 32, 17, 78, angle=2))
        svg.append(draw_realistic_finger(150, 40, 16, 70, angle=6))
        svg.append(draw_realistic_finger(168, 56, 14.5, 56, angle=10))
        # Thumb & Index touching in circle
        svg.append('''
        <g filter="url(#fingerShadow)">
          <!-- Curved Index -->
          <path d="M 108,105 C 102,78 78,82 78,102 C 78,118 92,125 106,122" stroke="url(#skinBase)" stroke-width="15" fill="none" stroke-linecap="round"/>
          <path d="M 108,105 C 102,78 78,82 78,102 C 78,118 92,125 106,122" stroke="#bd6b44" stroke-width="1.6" fill="none"/>
          <!-- Curved Thumb meeting Index tip -->
          <path d="M 88,145 C 75,138 72,122 84,115 C 92,112 100,118 104,120" stroke="url(#skinBase)" stroke-width="15" fill="none" stroke-linecap="round"/>
          <!-- Touch Point Highlight -->
          <circle cx="92" cy="116" r="3.5" fill="#fbcfe8" opacity="0.6"/>
        </g>
        ''')

    elif sign_type == "ily_sign":  # I LOVE YOU
        svg.append(draw_wrist())
        svg.append('''
        <path d="M 95,178 C 84,155 82,130 92,118 C 105,110 155,110 168,118 C 178,130 176,155 165,178 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # Extended Index & Pinky
        svg.append(draw_realistic_finger(110, 35, 17, 85, angle=-8))
        svg.append(draw_realistic_finger(168, 50, 15, 68, angle=14))
        # Middle & Ring curled
        svg.append(draw_curled_finger_pad(127, 122, 21, 23))
        svg.append(draw_curled_finger_pad(145, 126, 20, 22))
        # Thumb extended wide
        svg.append('''
        <g transform="rotate(-38 82 145)">
          <path d="M 68,145 C 64,120 70,105 82,90 C 94,88 102,96 100,108 C 98,125 96,145 92,155 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8" filter="url(#fingerShadow)"/>
          <ellipse cx="88" cy="98" rx="6.5" ry="8" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        </g>
        ''')

    elif sign_type == "l_shape":  # L
        svg.append(draw_wrist())
        svg.append('''
        <rect x="95" y="112" width="70" height="68" rx="20" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # Extended Index
        svg.append(draw_realistic_finger(115, 34, 17.5, 86, angle=0))
        # Middle, Ring, Pinky curled
        svg.append(draw_curled_finger_pad(132, 122, 21, 22))
        svg.append(draw_curled_finger_pad(148, 126, 20, 21))
        svg.append(draw_curled_finger_pad(162, 132, 18, 20))
        # Thumb extended perpendicular (90 degrees)
        svg.append('''
        <g transform="rotate(-78 95 155)">
          <path d="M 75,155 C 70,128 75,110 88,96 C 100,94 108,102 106,115 C 102,132 100,150 96,162 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8" filter="url(#fingerShadow)"/>
          <ellipse cx="94" cy="105" rx="6.5" ry="8" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        </g>
        ''')

    elif sign_type == "pinky_only":  # I
        svg.append(draw_wrist())
        svg.append('''
        <rect x="95" y="115" width="70" height="65" rx="20" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # Extended Pinky with nail
        svg.append(draw_realistic_finger(160, 52, 15, 68, angle=4))
        # 3 curled fingers
        svg.append(draw_curled_finger_pad(108, 118, 20, 22))
        svg.append(draw_curled_finger_pad(126, 116, 21, 23))
        svg.append(draw_curled_finger_pad(144, 118, 20, 22))
        # Thumb folded across
        svg.append('''
        <g filter="url(#fingerShadow)">
          <path d="M 90,145 C 88,130 102,122 125,124 C 138,126 142,138 136,146 C 122,148 100,154 90,145 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        </g>
        ''')

    elif sign_type == "index_only":  # 1, D
        svg.append(draw_wrist())
        svg.append('''
        <rect x="95" y="115" width="70" height="65" rx="20" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # Extended Index
        svg.append(draw_realistic_finger(115, 34, 17.5, 86, angle=0))
        # Curled middle, ring, pinky
        svg.append(draw_curled_finger_pad(132, 120, 21, 22))
        svg.append(draw_curled_finger_pad(148, 124, 20, 21))
        svg.append(draw_curled_finger_pad(162, 130, 18, 20))
        # Thumb resting over middle finger
        svg.append('''
        <g filter="url(#fingerShadow)">
          <path d="M 90,148 C 88,132 102,125 125,126 C 138,128 140,140 134,148 C 122,150 100,155 90,148 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <ellipse cx="130" cy="136" rx="5.5" ry="7" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        </g>
        ''')

    elif sign_type == "namaste":  # NAMASTE (Two Hands)
        svg.append('''
        <!-- Left Realistic Hand -->
        <g transform="translate(10, 0)">
          <path d="M 85,225 C 85,180 92,140 106,78 C 110,65 122,65 124,78 L 124,195 C 115,210 95,220 85,225 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <ellipse cx="118" cy="74" rx="4.5" ry="7" fill="url(#nailGrad)" stroke="#c27453" stroke-width="0.8"/>
          <!-- Knuckle Lines -->
          <path d="M 104,115 Q 112,118 120,115" stroke="#ad5c35" stroke-width="1.1" fill="none"/>
          <path d="M 98,148 Q 108,152 118,148" stroke="#ad5c35" stroke-width="1.1" fill="none"/>
        </g>
        <!-- Right Realistic Hand (Mirrored) -->
        <g transform="translate(-10, 0)">
          <path d="M 175,225 C 175,180 168,140 154,78 C 150,65 138,65 136,78 L 136,195 C 145,210 165,220 175,225 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <ellipse cx="142" cy="74" rx="4.5" ry="7" fill="url(#nailGrad)" stroke="#c27453" stroke-width="0.8"/>
          <path d="M 156,115 Q 148,118 140,115" stroke="#ad5c35" stroke-width="1.1" fill="none"/>
          <path d="M 162,148 Q 152,152 142,148" stroke="#ad5c35" stroke-width="1.1" fill="none"/>
        </g>
        <!-- Palm Contact Seam -->
        <line x1="130" y1="72" x2="130" y2="195" stroke="#bd6b44" stroke-width="2.5" stroke-linecap="round"/>
        <text x="130" y="246" font-family="system-ui" font-size="11.5" font-weight="700" fill="#2563eb" text-anchor="middle">Palms Pressed in Respect / Namaste</text>
        ''')

    elif sign_type == "two_hand_help":  # HELP (Two Hands)
        svg.append('''
        <!-- Bottom Open Base Hand (Horizontal) -->
        <g filter="url(#softShadow)">
          <path d="M 45,178 C 45,165 60,160 85,160 L 200,160 C 215,160 220,172 215,185 C 205,192 65,192 45,178 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <!-- Fingers of Base Hand -->
          <ellipse cx="205" cy="172" rx="6" ry="7" fill="url(#nailGrad)" stroke="#c27453" stroke-width="0.8"/>
        </g>
        <!-- Top Thumbs-Up Fist Resting on Base -->
        <g filter="url(#softShadow)" transform="translate(30, -32)">
          <rect x="75" y="132" width="60" height="55" rx="18" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <!-- 4 Curled Fingers -->
          <path d="M 85,148 Q 95,152 105,148" stroke="#ad5c35" stroke-width="1.2" fill="none"/>
          <path d="M 85,162 Q 95,166 105,162" stroke="#ad5c35" stroke-width="1.2" fill="none"/>
          <!-- Upright Thumbs-Up -->
          <path d="M 82,136 C 78,115 82,95 94,84 C 105,82 112,90 110,105 C 106,120 102,135 98,142 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <ellipse cx="98" cy="92" rx="6" ry="7.5" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        </g>
        <text x="130" y="246" font-family="system-ui" font-size="11.5" font-weight="700" fill="#2563eb" text-anchor="middle">Thumbs-Up Fist on Flat Base Palm</text>
        ''')

    elif sign_type == "two_hand_house":  # HOUSE (Two Hands)
        svg.append('''
        <!-- Left Angled Hand -->
        <path d="M 50,195 L 122,82 C 126,76 136,86 130,94 L 72,205 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <ellipse cx="126" cy="84" rx="4.5" ry="6" fill="url(#nailGrad)" stroke="#c27453" stroke-width="0.8"/>
        <!-- Right Angled Hand -->
        <path d="M 210,195 L 138,82 C 134,76 124,86 130,94 L 188,205 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <ellipse cx="134" cy="84" rx="4.5" ry="6" fill="url(#nailGrad)" stroke="#c27453" stroke-width="0.8"/>
        <!-- Roof Peak Connection -->
        <circle cx="130" cy="82" r="5" fill="#3b82f6"/>
        <text x="130" y="246" font-family="system-ui" font-size="11.5" font-weight="700" fill="#2563eb" text-anchor="middle">Fingertips Touching at Roof Angle</text>
        ''')

    elif sign_type == "two_hand_book":  # BOOK (Two Hands)
        svg.append('''
        <!-- Left Open Hand -->
        <path d="M 125,188 L 62,175 C 55,172 55,125 65,105 L 125,115 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <!-- Right Open Hand -->
        <path d="M 135,188 L 198,175 C 205,172 205,125 195,105 L 135,115 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <!-- Spine seam -->
        <line x1="130" y1="110" x2="130" y2="192" stroke="#bd6b44" stroke-width="3" stroke-linecap="round"/>
        <text x="130" y="246" font-family="system-ui" font-size="11.5" font-weight="700" fill="#2563eb" text-anchor="middle">Palms Open Side-by-Side (Book)</text>
        ''')

    elif sign_type == "two_hand_time":  # TIME (Two Hands)
        svg.append('''
        <!-- Base Forearm / Wrist with Watch -->
        <rect x="40" y="148" width="180" height="38" rx="10" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        <rect x="110" y="140" width="36" height="52" rx="8" fill="#0284c7" stroke="#0369a1" stroke-width="2"/>
        <circle cx="128" cy="166" r="12" fill="#e0f2fe"/>
        <!-- Pointing Hand -->
        <path d="M 128,68 L 128,136" stroke="url(#skinBase)" stroke-width="16" stroke-linecap="round"/>
        <path d="M 128,68 L 128,136" stroke="#bd6b44" stroke-width="1.8"/>
        <ellipse cx="128" cy="132" rx="6" ry="7" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        <text x="130" y="246" font-family="system-ui" font-size="11.5" font-weight="700" fill="#2563eb" text-anchor="middle">Index Taps Opposite Wrist Watch</text>
        ''')

    elif sign_type == "two_hand_clap":  # CLAP (Two Hands)
        svg.append('''
        <g transform="translate(0, 5)">
          <path d="M 85,185 C 70,158 75,118 102,96 L 118,145 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <path d="M 175,185 C 190,158 185,118 158,96 L 142,145 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
          <!-- Sound Impact Rings -->
          <circle cx="130" cy="132" r="12" fill="none" stroke="#f59e0b" stroke-width="2.5" opacity="0.8"/>
          <circle cx="130" cy="132" r="22" fill="none" stroke="#f59e0b" stroke-width="1.8" opacity="0.5"/>
        </g>
        <text x="130" y="246" font-family="system-ui" font-size="11.5" font-weight="700" fill="#2563eb" text-anchor="middle">Both Hands Clapping Together</text>
        ''')

    elif sign_type == "c_shape":  # C
        svg.append(draw_wrist())
        svg.append('''
        <!-- Curving C hand -->
        <path d="M 155,78 C 88,78 72,135 155,152" stroke="url(#skinBase)" stroke-width="28" stroke-linecap="round" fill="none"/>
        <path d="M 155,78 C 88,78 72,135 155,152" stroke="#bd6b44" stroke-width="1.8" stroke-linecap="round" fill="none"/>
        <!-- Fingertip and Thumb Nails -->
        <ellipse cx="152" cy="78" rx="7" ry="8" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        <ellipse cx="152" cy="152" rx="7" ry="8" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        ''')

    elif sign_type == "shaka":  # Y
        svg.append(draw_wrist())
        svg.append('''
        <rect x="95" y="112" width="70" height="68" rx="20" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8"/>
        ''')
        # Extended Pinky & Thumb
        svg.append(draw_realistic_finger(168, 55, 15, 68, angle=14))
        # 3 curled fingers
        svg.append(draw_curled_finger_pad(110, 118, 20, 22))
        svg.append(draw_curled_finger_pad(128, 116, 21, 23))
        svg.append(draw_curled_finger_pad(146, 118, 20, 22))
        # Extended Thumb
        svg.append('''
        <g transform="rotate(-42 82 145)">
          <path d="M 68,145 C 64,120 70,105 82,90 C 94,88 102,96 100,108 C 98,125 96,145 92,155 Z" fill="url(#skinBase)" stroke="#bd6b44" stroke-width="1.8" filter="url(#fingerShadow)"/>
          <ellipse cx="88" cy="98" rx="6.5" ry="8" fill="url(#nailGrad)" stroke="#c27453" stroke-width="1"/>
        </g>
        ''')

    else:  # Default Natural Multi-Finger
        svg.append(draw_wrist())
        svg.append(draw_palm())
        svg.append(draw_realistic_finger(112, 36, 17, 75, angle=-3))
        svg.append(draw_realistic_finger(134, 30, 17.5, 82, angle=2))

    svg.append('  </g>')
    svg.append('</svg>')
    return "\n".join(svg)


# Mapping of each sign to its realistic hand anatomical visual type
SIGN_MAP = {
    # Alphabets
    "A": "fist",
    "B": "open_palm",
    "C": "c_shape",
    "D": "index_only",
    "E": "fist",
    "F": "ok_circle",
    "G": "index_only",
    "H": "v_sign",
    "I": "pinky_only",
    "K": "v_sign",
    "L": "l_shape",
    "M": "fist",
    "N": "fist",
    "O": "ok_circle",
    "P": "v_sign",
    "Q": "index_only",
    "R": "v_sign",
    "S": "fist",
    "T": "fist",
    "U": "v_sign",
    "V": "v_sign",
    "W": "open_palm",
    "X": "index_only",
    "Y": "shaka",

    # Numbers
    "0": "ok_circle",
    "1": "index_only",
    "2": "v_sign",
    "3": "open_palm",
    "4": "open_palm",
    "5": "open_palm",
    "6": "ok_circle",
    "7": "ok_circle",
    "8": "ok_circle",
    "9": "ok_circle",

    # Words
    "HELLO": "open_palm",
    "THANK YOU": "open_palm",
    "YES": "fist",
    "NO": "fist",
    "HELP": "two_hand_help",
    "PLEASE": "open_palm",
    "I LOVE YOU": "ily_sign",
    "PEACE": "v_sign",
    "OKAY": "ok_circle",
    "STOP": "open_palm",

    # Two-Handed
    "NAMASTE": "namaste",
    "HOUSE": "two_hand_house",
    "BOOK": "two_hand_book",
    "TIME": "two_hand_time",
    "CLAP": "two_hand_clap",
}


def render_all():
    print("Rendering anatomically realistic hand vector illustrations...")
    count = 0
    for label, stype in SIGN_MAP.items():
        svg_content = generate_hand_svg(label, stype)
        filepath = os.path.join(IMG_DIR, f"{label}.svg")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(svg_content)
        count += 1
    print(f"Generated {count} realistic hand illustrations in {IMG_DIR}!")


if __name__ == "__main__":
    render_all()
