
import cv2
import os
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm

# Configuration
MARKER_ID = 1
SIZES_MM = [5, 8, 10, 15, 20, 25, 30, 40]
COPIES = 3
WHITE_MARGIN_MM = 2

OUTPUT_DIR = "stickers"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Same dictionary as existing scanner
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

# Generate high-resolution marker
marker = cv2.aruco.generateImageMarker(
    dictionary,
    MARKER_ID,
    1200
)

marker_path = os.path.join(
    OUTPUT_DIR, "marker_id_1.png"
)

cv2.imwrite(marker_path, marker)

# Create A4 printable PDF
pdf_path = os.path.join(
    OUTPUT_DIR, "glasses_stickers_A4.pdf"
)

pdf = canvas.Canvas(pdf_path, pagesize=A4)

page_width, page_height = A4

pdf.setTitle("Find My Things - Test Stickers")

pdf.setFont("Helvetica-Bold", 18)

pdf.drawString(
    15 * mm,
    page_height - 15 * mm,
    "Find My Things - Test Stickers"
)

pdf.setFont("Helvetica", 10)

pdf.drawString(
    15 * mm,
    page_height - 22 * mm,
    "ArUco 4x4_50 | Marker ID: 1"
)

pdf.drawString(
    15 * mm,
    page_height - 28 * mm,
    "Print at Actual Size (100%). Do not scale."
)

y = page_height - 40 * mm

for size in SIZES_MM:

    sticker_size = size + 2 * WHITE_MARGIN_MM
    row_height = (sticker_size + 10) * mm

    # Create another page if required
    if y - row_height < 15 * mm:
        pdf.showPage()
        y = page_height - 15 * mm

    pdf.setFont("Helvetica-Bold", 10)

    pdf.drawString(
        15 * mm,
        y - 4 * mm,
        f"{size} x {size} mm"
    )

    for copy in range(COPIES):

        x = (45 + copy * 50) * mm

        bottom = y - sticker_size * mm

        # Light grey cutting outline
        pdf.setStrokeColorRGB(0.75, 0.75, 0.75)
        pdf.setLineWidth(0.3)

        pdf.rect(
            x,
            bottom,
            sticker_size * mm,
            sticker_size * mm
        )

        # Marker with white margin
        pdf.drawImage(
            marker_path,
            x + WHITE_MARGIN_MM * mm,
            bottom + WHITE_MARGIN_MM * mm,
            width=size * mm,
            height=size * mm
        )

    # Generate individual PNG at 600 DPI
    dpi = 600

    marker_pixels = round(size / 25.4 * dpi)
    margin_pixels = round(
        WHITE_MARGIN_MM / 25.4 * dpi
    )

    resized = cv2.resize(
        marker,
        (marker_pixels, marker_pixels),
        interpolation=cv2.INTER_NEAREST
    )

    bordered = cv2.copyMakeBorder(
        resized,
        margin_pixels,
        margin_pixels,
        margin_pixels,
        margin_pixels,
        cv2.BORDER_CONSTANT,
        value=255
    )

    image = Image.fromarray(bordered)

    image.save(
        os.path.join(
            OUTPUT_DIR,
            f"glasses_marker_{size}mm.png"
        ),
        dpi=(dpi, dpi)
    )

    y -= row_height

# Add calibration line
if y < 25 * mm:
    pdf.showPage()
    y = page_height - 20 * mm

pdf.setStrokeColorRGB(0, 0, 0)
pdf.setLineWidth(0.8)

pdf.line(
    15 * mm, y,
    65 * mm, y
)

pdf.setFont("Helvetica", 9)

pdf.drawString(
    15 * mm,
    y - 5 * mm,
    "Calibration line: exactly 50 mm"
)

pdf.save()

print("Sticker generation completed!")
print(f"Printable PDF: {pdf_path}")
print(f"Individual PNG files: {OUTPUT_DIR}")
