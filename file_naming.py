import cv2
import numpy as np
import ollama
from pathlib import Path
import os
import re
from colorama import Fore, Back
import tkinter as tk

#expects folder of PNGs
input_dir = Path('hailpad_photos_png')
output_dir = Path('hailpad_photos_named')
output_dir.mkdir(exist_ok=True)

#find the angle of the longest line in the image
def get_angle(img, img_name):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=200, maxLineGap=20)
    #print(lines)
    if lines is None:
        print('found no lines!')
        return 0.0

    angles = []
    lengths = []
    for line in lines:
        x1, y1, x2, y2 = line
        angle = np.degrees(np.arctan2(y2-y1, x2-x1))
        #filtering for lines only very near horizontal
        if abs(angle) < 5:
            angles.append(angle)
            lengths.append(np.hypot(x2-x1, y2-y1))

    if not angles:
        print('found no angles!')
        return 0.0

    print(f'{img_name}: Angle of longest line: {round(angles[np.argmax(lengths)], 2)}°. Length of longest line: {round(lengths[np.argmax(lengths)], 2)}px')
    return angles[np.argmax(lengths)] #return the angle of the longest line (will be the yardstick)

#rotate the image based on the longest angle present, 
def rotate_image(img, angle, index):
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    aligned = cv2.warpAffine(img, matrix, (w,h), flags = cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return aligned
'''
    if rotation_left[index] == True:
        return cv2.rotate(aligned, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotation_left[index] == False:
        return cv2.rotate(aligned, cv2.ROTATE_90_CLOCKWISE)
'''

vllm_prompt = (
    "read only the upright handwritten text on the label written in black marker on a white paper. "
    "the label will ALWAYS be in the format 'IOP#_(HP1/HP2/SUMHO2/MESOA/MESOB/MORC)_L#'"
    "the only 'I' present is in the IOP, there are no lowercase 'l', so everything that looks like that is a '1'. The number following the 'IOP' and the 'L' may be 1 or 2 digits."
    "ignore any text or markings on the foam pad and the yardstick. "
    "return only the transcribed label text, nothing else."
)

#using a local llm to automatically get the label text. needs at least 8gb of vram, i think 
def extract_text(img, img_num, max_dim=256):
    h, w = img.shape[:2]

    # optional downscale if the crop is still large
    scale = min(max_dim / max(h, w), 1.0)
    #print(scale)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    print(f'new dims: {h}, {w}')
    _, buf = cv2.imencode('.png', img)
    print(f'Calling VLLM for {img_num}')
    res = ollama.chat(
        model='qwen2.5vl:3b',
        options={
            'num_ctx': 1024,
            'num_predict': 30,
        },
        messages=[{
            'role': 'user',
            'content': vllm_prompt,
            'images': [buf.tobytes()]
        }]
    )
    response = res['message']['content'].strip()
    confirm = input(f'{img_path}: response:' + Fore.YELLOW + f'{response}' + Fore.RESET + '. Is this correct (y/n) [q to quit]? ').lower().strip()
    if confirm == 'y':
        return response
    elif confirm == 'n':
        corrected_label = input(f'Enter correct label for {img_path}: ')
        return corrected_label
    elif confirm == 'q':
        exit()
    else:
        print('Did not understand command, exiting.')
        exit()

#creates a pop-up window that shows the cropped/rotated label and a text input field to type in the label
def manual_label(img, max_w=900, max_h=450):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # encode as png bytes for tkinter photoimage
    _, buf = cv2.imencode(".png", img)

    result = {"text": ""}

    root = tk.Tk()
    root.title("enter label (enter to save, esc to skip, ctrl-q to quit)")
    root.attributes("-topmost", True)

    photo = tk.PhotoImage(data=buf.tobytes())
    tk.Label(root, image=photo).pack(padx=10, pady=10)

    entry = tk.Entry(root, font=("Segoe UI", 14), width=35)
    entry.pack(padx=10, pady=(0, 10))
    entry.focus_force()

    def submit(event=None):
        result["text"] = entry.get().strip()
        root.destroy()

    def skip(event=None):
        root.destroy()

    def end(event=None):
        result['text'] = None
        root.destroy()

    root.bind("<Return>", submit)
    root.bind("<Escape>", skip)
    root.bind("<Control-q>", end)
    root.protocol('WM_DELETE_WINDOW', end)
    root.mainloop()

    return result["text"]

i = 0

#saves progress of what files have already been processed, so it loads to the oldest (lowest file #) unprocessed file
progress_file = Path("progress.txt")
done = set(progress_file.read_text().splitlines()) if progress_file.exists() else set()

#initial rotation/alignment
for i, img_path in enumerate(sorted(input_dir.glob('*.png'))):
    if img_path.name in done:
        continue

    img = cv2.imread(str(img_path))
    img_number = int(img_path.name[4:8]) #get image name from DSC_####.png format
    #with these file numbers, the label is facing to the right, with others its facing to the left.
    if img_number in [9050, 9073, 9074, 9078] or (img_number >= 9080 and img_number <= 9145) or (img_number >= 9147 and img_number <= 9216):
        rotation_left = False
    else:
        rotation_left = True
    angle = get_angle(img, img_path.name)
    aligned = rotate_image(img, angle, i)
    #cv2.imwrite(str(output_dir / img_path.name), aligned)
    for_ocr = cv2.rotate(aligned, cv2.ROTATE_90_COUNTERCLOCKWISE if rotation_left else cv2.ROTATE_90_CLOCKWISE) #rotate left or right to have text upright, seperate object from aligned one.
    h, w = for_ocr.shape[:2]

    #if the rotated image has label at top or bottom, use that small crop to ocr it
    #0 = top of image/left of image. h/w is bottom/right sides
    if rotation_left:
        ocr_crop = for_ocr[0:int(h*0.5), int(w*0.15):int(w*0.85)]
    else:
        ocr_crop = for_ocr[int(h*0.5):h, int(w*0.15):int(w*0.85)]


    label = manual_label(ocr_crop)
    if label is None:
        break

    if label:
        label = re.sub(r'[<>:"/\\|?*\n\r]', "", label).strip() #shouldnt be an issue but in case theres forbidden characters in the name
        out_path = output_dir / f'{label}.png'
        while out_path.exists(): #if theres already 1 image of that pad, this image must be the 'deepest dent' indicator image
            out_path = output_dir / f'{label}_DD.png'

        cv2.imwrite(str(out_path), aligned)
        print(Fore.GREEN + 'Saved' + Fore.RESET + f'{img_number} to {str(out_path)}. File {i+1}')
        i += 1
    with open(progress_file, 'a') as f:
        f.write(f'{img_path.name}\n')

