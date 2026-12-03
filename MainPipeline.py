import os
import sys
import time
import queue
import difflib
import math
import csv

import numpy as np
import cv2
import sounddevice as sd
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForTokenClassification
from scipy.signal import resample
from pmr_elirobots_sdk import EC
from roboticstoolbox import DHRobot, RevoluteDH
from spatialmath.pose3d import SE3
import unicodedata
import re

# =============================================================================
# 1. CAPTURA DE ÁUDIO E TRANSCRIÇÃO (WHISPER)
# =============================================================================

ID_DO_MICROFONE = 1
SAMPLE_RATE_WHISPER = 16000
DURACAO_BLOCO_SEG = 0.5  # Janela de áudio por bloco em segundos
info_device = sd.query_devices(ID_DO_MICROFONE, 'input')
SAMPLE_RATE_MIC = int(info_device['default_samplerate'])
CHANNELS_MIC = int(info_device['max_input_channels']) if info_device['max_input_channels'] > 0 else 1
BLOCK_SIZE = int(SAMPLE_RATE_MIC * DURACAO_BLOCO_SEG)

print(f"Microfone detectado: {info_device['name']}")
print(f"Taxa nativa: {SAMPLE_RATE_MIC} Hz | Canais: {CHANNELS_MIC} | Block size: {BLOCK_SIZE}")

print("\nCarregando o modelo Whisper...")
model = WhisperModel("base", device="cpu", compute_type="float32") 

q = queue.Queue()
audio_buffer = [] 

def callback(indata, frames, tempo, status):
    if status:
        print(status, file=sys.stderr)
    # Se o microfone tiver mais de 1 canal, pega a média dos canais para converter para mono
    if indata.shape[1] > 1:
        mono_data = np.mean(indata, axis=1)
    else:
        mono_data = indata.flatten()
    q.put(mono_data.copy())

frase_final = ""
falou_alguma_coisa = False
tempo_ultimo_som_alto = time.time()
tempo_inicio_fala = None
LIMITE_DE_VOLUME = 0.03 

print("\nGravando (fale agora)...")

try:
    with sd.InputStream(samplerate=SAMPLE_RATE_MIC, blocksize=BLOCK_SIZE, device=ID_DO_MICROFONE,
                        dtype='float32', channels=CHANNELS_MIC, callback=callback):
        
        tempo_inicio_geral = time.time()
        
        while True:
            amostras = q.get()
            volume_atual = np.max(np.abs(amostras))
            
            if volume_atual > LIMITE_DE_VOLUME:
                if not falou_alguma_coisa:
                    tempo_inicio_fala = time.time()
                falou_alguma_coisa = True
                tempo_ultimo_som_alto = time.time() 
            
            if falou_alguma_coisa:
                audio_buffer.append(amostras)
            
            if falou_alguma_coisa and ((time.time() - tempo_ultimo_som_alto > 3) or (time.time() - tempo_inicio_fala > 10)):
                print("[Silêncio ou tempo limite detectado] Processando e reamostrando áudio...")
                audio_completo_mic = np.concatenate(audio_buffer, axis=0)
                
                # Resampling dinâmico baseado no SAMPLE_RATE_MIC obtido do hardware
                num_amostras_dest = int(len(audio_completo_mic) * SAMPLE_RATE_WHISPER / SAMPLE_RATE_MIC)
                audio_completo_16k = resample(audio_completo_mic, num_amostras_dest).astype(np.float32)
                print("Transcrevendo com Whisper...")
                segments, info = model.transcribe(audio_completo_16k, beam_size=5, language="pt")
                frase_final = " ".join([segment.text for segment in segments]).strip()
                break
                
            if not falou_alguma_coisa and (time.time() - tempo_inicio_geral > 10):
                print("[Nenhuma voz detectada por 10 segundos.]")
                break

except KeyboardInterrupt:
    print("\nGravação interrompida.")
except Exception as e:
    print(f"\nErro na gravação: {e}")

print(f"Frase registrada para processamento: '{frase_final}'")
frase_final="cubo azul"
# =============================================================================
# 2. PROCESSAMENTO DE LINGUAGEM NATURAL (NER)
# =============================================================================
import unicodedata
import re

path = "modelo_ner_objetos_v4" 
tokenizer = AutoTokenizer.from_pretrained(path)
model_ner = AutoModelForTokenClassification.from_pretrained(path)

sinonimos = {
    "cilindro": "cilindro", "cilindrinho": "cilindro", "tubo": "cilindro", "cilindros": "cilindro",
    "quadrado": "cubo", "quadradinho": "cubo", "quadradao": "cubo", "bloco": "cubo", "cubos": "cubo"
}

formas_oficiais = ["cubo", "cilindro"]
cores_oficiais = ["azul", "vermelho", "verde", "amarelo", "laranja"]

frase_limpa = unicodedata.normalize("NFKC", frase_final)
frase_limpa = re.sub(r'[^\w\s]', '', frase_limpa)
frase_limpa = " ".join(frase_limpa.split()).lower()

print(f"Frase sanitizada para o NER: '{frase_limpa}'")

inputs = tokenizer(frase_limpa, return_tensors="pt")
with torch.no_grad():
    outputs = model_ner(**inputs).logits

probabilities = F.softmax(outputs, dim=2)
confidences, predictions = torch.max(probabilities, dim=2)

labels = [model_ner.config.id2label[id.item()] for id in predictions[0]]
scores = confidences[0].tolist()
word_ids = inputs.word_ids()

entities = []
current_word_id = None
current_entity = None

for idx, word_id in enumerate(word_ids):
    if word_id is None: 
        continue
    
    label = labels[idx]
    score = scores[idx]
    
    if word_id != current_word_id:
        if current_entity and current_entity["entity_group"] != 'O':
            entities.append(current_entity)
        
        span = inputs.token_to_chars(0, idx)
        current_entity = {
            "word": frase_limpa[span.start:span.end],
            "entity_group": label,
            "score": score,
            "count": 1 
        }
        current_word_id = word_id
    else:
        current_entity["score"] += score
        current_entity["count"] += 1
        span = inputs.token_to_chars(0, idx)
        if span and current_entity:
            current_entity["word"] = frase_limpa[frase_limpa.find(current_entity["word"]):span.end]

if current_entity and current_entity["entity_group"] != 'O':
    entities.append(current_entity)

comando_robotica = {"forma": None, "cor": None}

print("\n--- Resultados NER ---")
if not entities:
    print("Nenhuma entidade detectada.")
else:
    for e in entities:
        e["score"] = round(e["score"] / e["count"], 4)
        del e["count"] 
        
        palavra_bruta = e["word"].lower().strip()
        classe_limpa = e['entity_group'].replace("B-", "").replace("I-", "").upper()
        
        palavra_base = sinonimos.get(palavra_bruta, palavra_bruta)
        
        match_forma = difflib.get_close_matches(palavra_base, formas_oficiais, n=1, cutoff=0.5)
        match_cor = difflib.get_close_matches(palavra_base, cores_oficiais, n=1, cutoff=0.5)
        
        norm_forma = match_forma[0] if match_forma else None
        norm_cor = match_cor[0] if match_cor else None
        
        print(f"Extraído: '{e['word']}' -> Base: '{palavra_base}' | Classe: {classe_limpa} | Confiança: {e['score']:.2%}")
        
        if ("FORMA" in classe_limpa or "OBJECT" in classe_limpa) or norm_forma:
            if norm_forma in formas_oficiais:
                comando_robotica["forma"] = norm_forma.capitalize()
                
        if ("COR" in classe_limpa or "COLOR" in classe_limpa) or norm_cor:
            if norm_cor in cores_oficiais:
                comando_robotica["cor"] = norm_cor.capitalize()

print(f"\nComando Gerado para o Robô: {comando_robotica}")

# =============================================================================
# 3. VISÃO COMPUTACIONAL E PROCESSAMENTO DE IMAGEM
# =============================================================================
import os
import glob
import math
import time
import csv
import cv2
import numpy as np

PASTA_CAPTURAS = "capturas_mesa"
os.makedirs(PASTA_CAPTURAS, exist_ok=True)

camera_matrix = np.array([
    [784.2160360731144, 0.0, 653.1266171264956],
    [0.0, 782.0347545691791, 366.9501510568634],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

dist_coeffs = np.array([
    0.09890511905738507,
    -0.2266349822593818,
    -0.00025957618965147874,
    0.003122301879993878,
    0.10053612379199506
], dtype=np.float32)

BOARD_SIZE_MM = 500.0  
TABLE_SIZE_MM = 500.0  
OBJECT_HEIGHT_MM = 40.0  

output_width = 800
output_height = 800
PIXELS_PER_MM = output_width / BOARD_SIZE_MM 

MIN_CIRCLE_DIAMETER_MM = 30.0
MIN_RADIUS_PX = (MIN_CIRCLE_DIAMETER_MM / 2.0) * PIXELS_PER_MM 

MIN_SQUARE_SIDE_MM = 34.0
MIN_SQUARE_SIDE_PX = MIN_SQUARE_SIDE_MM * PIXELS_PER_MM

object_points_ground = np.array([
    [0.0, 0.0, 0.0],
    [BOARD_SIZE_MM, 0.0, 0.0],
    [BOARD_SIZE_MM, BOARD_SIZE_MM, 0.0],
    [0.0, BOARD_SIZE_MM, 0.0]
], dtype=np.float32)

object_points_4cm = np.array([
    [0.0, 0.0, OBJECT_HEIGHT_MM],
    [BOARD_SIZE_MM, 0.0, OBJECT_HEIGHT_MM],
    [BOARD_SIZE_MM, BOARD_SIZE_MM, OBJECT_HEIGHT_MM],
    [0.0, BOARD_SIZE_MM, OBJECT_HEIGHT_MM]
], dtype=np.float32)

dst_points = np.float32([
    [0, output_height - 1],                  
    [output_width - 1, output_height - 1],   
    [output_width - 1, 0],                  
    [0, 0]                                  
])

def detect_color_hsv(image_bgr, contour):
    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    
    hsv_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mean_val = cv2.mean(hsv_img, mask=mask)
    
    h, s, v = mean_val[0], mean_val[1], mean_val[2]
    
    if s < 40 and v > 200:
        return "White"
    elif s < 40 and v <= 200:
        return "Gray/Black"
    
    if (h < 10 or h > 160):
        return "Vermelho"
    elif 10 <= h < 25:
        return "Laranja"
    elif 25 <= h < 35:
        return "Amarelo"
    elif 35 <= h < 85:
        return "Verde"
    elif 85 <= h < 130:
        return "Azul"
    elif 130 <= h <= 160:
        return "Roxo"
    
    return "Unknown"

def processar_frame_retificado(rectified_feed):
    dict_objetos = {}
    img_anotada = rectified_feed.copy()
    
    blur = cv2.bilateralFilter(rectified_feed, 5, 50, 50)
    canny_edges = cv2.Canny(blur, 40, 120)
    
    kernel = np.ones((5, 5), np.uint8)
    closed_edges = cv2.morphologyEx(canny_edges, cv2.MORPH_CLOSE, kernel)
    
    contours, hierarchy = cv2.findContours(closed_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if hierarchy is not None:
        for i, cnt in enumerate(contours):
            parent_idx = hierarchy[0][i][3]
            if parent_idx != -1:
                area = cv2.contourArea(cnt)
                if area < 500:  
                    continue
                    
                shape = None
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                circle_area = math.pi * (radius ** 2)
                circularity = area / circle_area if circle_area > 0 else 0

                rect = cv2.minAreaRect(cnt)
                (rw, rh) = rect[1]
                box_area = rw * rh
                rectangularity = area / box_area if box_area > 0 else 0
                aspect_ratio = min(rw, rh) / max(rw, rh) if max(rw, rh) > 0 else 0

                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
                num_corners = len(approx)

                if circularity > 0.70 and radius >= MIN_RADIUS_PX:
                    shape = "Cilindro"
                elif rectangularity > 0.78 and aspect_ratio > 0.65 and (4 <= num_corners <= 6):
                    if rw >= MIN_SQUARE_SIDE_PX and rh >= MIN_SQUARE_SIDE_PX:
                        shape = "Cubo"
                
                if shape is not None:
                    color_label = detect_color_hsv(rectified_feed, cnt)
                    
                    if color_label in ["White", "Gray/Black"]:
                        continue

                    M = cv2.moments(cnt)
                    cX_px = int(M["m10"] / M["m00"]) if M["m00"] != 0 else int(cx)
                    cY_px = int(M["m01"] / M["m00"]) if M["m01"] != 0 else int(cy)
                        
                    cX_mm = round(cX_px / PIXELS_PER_MM, 2)
                    raw_cY_mm = BOARD_SIZE_MM - (cY_px / PIXELS_PER_MM)
                    cY_mm = round(TABLE_SIZE_MM - raw_cY_mm, 2)
                    
                    obj_key = (shape, color_label)
                    
                    dict_objetos[obj_key] = {
                        "shape": shape,
                        "color": color_label,
                        "x_mm": cX_mm,
                        "y_mm": cY_mm
                    }
                    
                    cv2.drawContours(img_anotada, [cnt], -1, (0, 255, 0), 2)
                    cv2.circle(img_anotada, (cX_px, cY_px), 5, (0, 0, 255), -1)
                    
                    text_shape = f"{color_label} {shape}"
                    text_coords = f"X:{cX_mm:.0f}mm Y:{cY_mm:.0f}mm"
                    
                    cv2.putText(img_anotada, text_shape, (cX_px - 40, cY_px - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)
                    cv2.putText(img_anotada, text_coords, (cX_px - 40, cY_px + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                    
    return dict_objetos, img_anotada

# Verifica se já existe imagem salva na pasta
imagens_salvas = sorted(glob.glob(os.path.join(PASTA_CAPTURAS, "*.png")))
reutilizar_imagem = False
caminho_imagem_existente = None

if imagens_salvas:
    caminho_imagem_existente = imagens_salvas[-1]
    resposta = input(f"\nImagem encontrada em '{caminho_imagem_existente}'. Deseja reutilizar a última imagem? (S/n): ").strip().lower()
    if resposta != 'n':
        reutilizar_imagem = True
else:
    print(f"\nNenhuma imagem encontrada em '{PASTA_CAPTURAS}'. Iniciando captura via câmera...")

detected_dict = {}

if reutilizar_imagem:
    print(f"Carregando imagem salva: {caminho_imagem_existente}")
    rectified_feed = cv2.imread(caminho_imagem_existente)
    detected_dict, img_resultado = processar_frame_retificado(rectified_feed)
    
    cv2.imshow("Passo 3: Resultado Final (Imagem Salva)", img_resultado)
    cv2.waitKey(2000)
    cv2.destroyAllWindows()
else:
    selected_points = []
    def select_points(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(selected_points) < 4:
            selected_points.append([x, y])

    cap = cv2.VideoCapture(2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow("Live Feed")
    cv2.setMouseCallback("Live Feed", select_points)

    matrix = None
    start_time = None
    RUN_DURATION_SEC = 5.0
    ultimo_rectified_feed = None

    print("Please select 4 ground corners in the window...")

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

            frame = cv2.undistort(raw_frame, camera_matrix, dist_coeffs)

            if len(selected_points) == 4 and matrix is None:
                image_points = np.array(selected_points, dtype=np.float32)
                
                success, rvec, tvec = cv2.solvePnP(
                    object_points_ground, image_points, camera_matrix, None
                )
                
                if success:
                    projected_points_4cm, _ = cv2.projectPoints(
                        object_points_4cm, rvec, tvec, camera_matrix, None
                    )
                    src_points_elevated = projected_points_4cm.reshape(4, 2)
                    matrix = cv2.getPerspectiveTransform(src_points_elevated, dst_points)
                    cv2.destroyWindow("Live Feed")
                    start_time = time.time()
                    print(f"Calibration complete. Starting {RUN_DURATION_SEC}s detection run...")

            if matrix is not None:
                elapsed = time.time() - start_time
                if elapsed >= RUN_DURATION_SEC:
                    print("5 seconds elapsed. Stopping detection.")
                    break

                rectified_feed = cv2.warpPerspective(frame, matrix, (output_width, output_height))
                ultimo_rectified_feed = rectified_feed.copy()
                
                detected_dict, img_resultado = processar_frame_retificado(rectified_feed)
                cv2.imshow("Passo 3: Resultado Final", img_resultado)
            else:
                labels = ["1: Inf. Esquerdo", "2: Inf. Direito", "3: Sup. Direito", "4: Sup. Esquerdo"]
                for idx, pt in enumerate(selected_points):
                    cv2.circle(frame, tuple(pt), 6, (0, 255, 0), -1)
                    cv2.putText(frame, labels[idx], (pt[0] + 10, pt[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.imshow("Live Feed", frame)

            if cv2.waitKey(1) & 0xFF in (27, ord('q'), ord('Q')):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if ultimo_rectified_feed is not None:
        for arquivo_antigo in glob.glob(os.path.join(PASTA_CAPTURAS, "*")):
            os.remove(arquivo_antigo)
        
        novo_caminho = os.path.join(PASTA_CAPTURAS, f"mesa_{int(time.time())}.png")
        cv2.imwrite(novo_caminho, ultimo_rectified_feed)
        print(f"Nova imagem salva em '{novo_caminho}' (arquivos anteriores removidos).")

final_objects = list(detected_dict.values())

if final_objects:
    csv_file = "detected_objects.csv"
    with open(csv_file, mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["shape", "color", "x_mm", "y_mm"])
        writer.writeheader()
        writer.writerows(final_objects)
# =============================================================================
# 4. BUSCA DO ALVO E CINEMÁTICA DO ROBÔ
# =============================================================================
chave_busca = (comando_robotica["forma"], comando_robotica["cor"])
alvo_encontrado = detected_dict.get(chave_busca)

if alvo_encontrado:
    alvo_x_mm = alvo_encontrado["x_mm"]
    alvo_y_mm = alvo_encontrado["y_mm"]
    print(f"\nObjeto alvo encontrado! Forma: {alvo_encontrado['shape']}, Cor: {alvo_encontrado['color']}")
    print(f"Coordenadas na mesa: X = {alvo_x_mm} mm, Y = {alvo_y_mm} mm")
else:
    alvo_x_mm = None
    alvo_y_mm = None
    print(f"\nObjeto alvo com forma '{comando_robotica['forma']}' e cor '{comando_robotica['cor']}' não foi detectado na visão.")

def degrees_to_rad(deg: float):
    return deg * np.pi / 180

def rad_to_degree(rad: float):
    return rad * 180 / np.pi

def create_ec63_robot() -> DHRobot:
    full_spin = degrees_to_rad(360) * np.array([-1, 1])
    partial_spin = degrees_to_rad(158) * np.array([-1, 1])
    links = [
        RevoluteDH(d=0.1400, a=0.000, alpha=-np.pi / 2, qlim=full_spin),
        RevoluteDH(d=0.0000, a=0.270, alpha=0.0, qlim=full_spin),
        RevoluteDH(d=0.0000, a=0.256, alpha=0.0, qlim=partial_spin),
        RevoluteDH(d=0.1035, a=0.000, alpha=-np.pi / 2, qlim=full_spin),
        RevoluteDH(d=0.0980, a=0.000, alpha=-np.pi / 2, qlim=full_spin),
        RevoluteDH(d=0.0890, a=0.000, alpha=0.0, qlim=full_spin),
    ]
    return DHRobot(links)

if __name__ == "__main__":
    ec63_robot = create_ec63_robot()
    phy_robot = EC("192.168.1.201", auto_connect=True)
    phy_robot.robot_servo_on()

    q0 = np.array([
        degrees_to_rad(90),
        degrees_to_rad(-155),
        degrees_to_rad(100),
        degrees_to_rad(-35),
        degrees_to_rad(90),
        0.0,
    ])

    def move_to_base(point: np.ndarray):
        orientacao_inicial = R.from_euler("xyz", [np.pi, 0, 0])
        pose = np.empty((4, 4))
        pose[:3, :3] = orientacao_inicial.as_matrix()
        pose[:3, 3] = point.transpose()
        pose[3, :] = np.array([0, 0, 0, 1])

        sol = ec63_robot.ikine_LM(pose, q0=q0)
        if not sol.success:
            print("PANIC!")
            return

        q_rad = [rad_to_degree(ang) for ang in sol.q]
        phy_robot.move_joint(q_rad, speed=8)

    origin = np.array([-310.5, 118.0, 200]) * 1e-3
    alpha_deg = 2.30698
    R_table = R.from_euler('z', alpha_deg, degrees=True)

    if alvo_x_mm is not None and alvo_y_mm is not None:
        offset_alvo = np.array([alvo_y_mm, alvo_x_mm, 0.0]) * 1e-3
        p_alvo = origin + R_table.apply(offset_alvo)
        print(f"Movendo robô para o objeto em: {p_alvo * 1e3} mm")
        phy_robot.set_digital_io("Y048", 0)
        move_to_base(p_alvo)
        time.sleep(1)
        p_alvo_low = origin + R_table.apply(np.array([alvo_y_mm,alvo_x_mm,-30])*1e-3)
        p_alvo_low2 = origin + R_table.apply(np.array([alvo_y_mm,alvo_x_mm,-45])*1e-3)
        move_to_base(p_alvo_low)
        time.sleep(4)
        move_to_base(p_alvo_low2)
        phy_robot.set_digital_io("Y048", 1)
        phy_robot.set_digital_io("Y049", 1)

