#!/usr/bin/env python3
"""
Extração de Faces do FaceForensics++ (FF++ c23) seguindo o protocolo canônico da literatura.

Protocolo Canônico da Literatura (Rossler et al., ICCV 2019 / DeepfakeBench, CVPR 2024 / SBI, CVPR 2022):
  1. 30 quadros amostrados uniformemente por vídeo.
  2. Detecção facial com YuNet (SOTA ONNX leve) e margem de 1.3x ao redor da face para capturar
     fronteiras de mistura (blending boundaries), queixo, testa e contornos.
  3. Redimensionamento de alta qualidade para 256x256 pixels com interpolação bicúbica.
  4. Organização estruturada e geração automática de manifestos canônicos (train.csv, val.csv, test.csv)
     baseados nos splits oficiais da TUM (720 treino, 140 validação, 140 teste).
  5. Processamento paralelo multithreaded/multiprocessado otimizado para CPU multicore.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


DATASET_PATHS = {
    'original': 'original_sequences/youtube/c23/videos',
    'Deepfakes': 'manipulated_sequences/Deepfakes/c23/videos',
    'Face2Face': 'manipulated_sequences/Face2Face/c23/videos',
    'FaceSwap': 'manipulated_sequences/FaceSwap/c23/videos',
    'NeuralTextures': 'manipulated_sequences/NeuralTextures/c23/videos',
}

# Inicializador de worker para instanciar detector por processo
_worker_detector = None


def init_worker(model_path: str):
    """Inicializa um detector YuNet isolado por processo."""
    global _worker_detector
    _worker_detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config='',
        input_size=(640, 480),
        score_threshold=0.5,
        nms_threshold=0.3,
        top_k=5000
    )


def extract_faces_from_video(
    video_path: str,
    out_dir: str,
    num_frames: int = 30,
    margin: float = 1.3,
    image_size: int = 256,
    quality: int = 95
) -> Tuple[str, int, int]:
    """
    Processa um único vídeo:
      - Amostra num_frames uniformemente.
      - Detecta a maior face em cada quadro.
      - Aplica margem canônica (1.3x) e redimensiona para image_size x image_size.
      - Salva com verificação de integridade e suporte a retomada (resume).
    Retorna: (video_stem, total_salvo, esperado)
    """
    global _worker_detector
    stem = Path(video_path).stem
    os.makedirs(out_dir, exist_ok=True)

    # Verifica se já foi extraído previamente (resume)
    existing = list(Path(out_dir).glob(f'{stem}_f*.jpg'))
    if len(existing) == num_frames:
        return stem, len(existing), num_frames

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return stem, 0, num_frames

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return stem, 0, num_frames

    if total_frames <= num_frames:
        indices = list(range(total_frames))
    else:
        indices = [
            int(round(i * (total_frames - 1) / (num_frames - 1)))
            for i in range(num_frames)
        ]

    saved = 0
    last_valid_box = None

    for idx in indices:
        out_file = os.path.join(out_dir, f'{stem}_f{idx:04d}.jpg')
        if os.path.exists(out_file) and os.path.getsize(out_file) > 1024:
            saved += 1
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        h, w = frame.shape[:2]
        _worker_detector.setInputSize((w, h))
        _, faces = _worker_detector.detect(frame)

        selected_box = None
        if faces is not None and len(faces) > 0:
            # Seleciona a face com maior área
            sorted_faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            box = sorted_faces[0][:4]
            selected_box = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            last_valid_box = selected_box
        elif last_valid_box is not None:
            # Rastreamento temporal de fallback
            selected_box = last_valid_box
        else:
            # Fallback seguro: centro do quadro
            cw, ch = min(w, h) * 0.6, min(w, h) * 0.6
            selected_box = (w / 2 - cw / 2, h / 2 - ch / 2, cw, ch)

        x, y, bw, bh = selected_box
        xc, yc = x + bw / 2.0, y + bh / 2.0
        side = max(bw, bh) * margin

        x1 = max(0, int(round(xc - side / 2.0)))
        y1 = max(0, int(round(yc - side / 2.0)))
        x2 = min(w, int(round(xc + side / 2.0)))
        y2 = min(h, int(round(yc + side / 2.0)))

        # Garante dimensões válidas
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            continue

        crop = frame[y1:y2, x1:x2]
        crop_resized = cv2.resize(
            crop, (image_size, image_size), interpolation=cv2.INTER_CUBIC
        )

        cv2.imwrite(out_file, crop_resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
        saved += 1

    cap.release()
    return stem, saved, num_frames


def build_split_mapping(splits_dir: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Carrega os splits oficiais da TUM e mapeia IDs para 'train', 'val' ou 'test'.
    Retorna: (mapa_reais, mapa_falsos)
    """
    real_split_map = {}
    fake_split_map = {}

    for split_name in ['train', 'val', 'test']:
        json_path = os.path.join(splits_dir, f'{split_name}.json')
        if not os.path.exists(json_path):
            raise FileNotFoundError(f'Split oficial {json_path} não encontrado.')

        with open(json_path, 'r', encoding='utf-8') as f:
            pairs = json.load(f)

        for p in pairs:
            # Vídeos reais originais (ambos do par)
            real_split_map[p[0]] = split_name
            real_split_map[p[1]] = split_name
            # Vídeos falsos sintetizados (ambas as ordens de troca)
            fake_split_map[f'{p[0]}_{p[1]}'] = split_name
            fake_split_map[f'{p[1]}_{p[0]}'] = split_name

    return real_split_map, fake_split_map


def generate_manifests(
    crops_root: str,
    manifest_dir: str,
    real_split_map: Dict[str, str],
    fake_split_map: Dict[str, str]
):
    """
    Gera data/ffpp/train.csv, val.csv e test.csv com esquema compatível com o pipeline do benchmark.
    """
    os.makedirs(manifest_dir, exist_ok=True)
    records = {'train': [], 'val': [], 'test': []}

    crops_path = Path(crops_root)

    for method, rel_dir in DATASET_PATHS.items():
        is_real = (method == 'original')
        label = 0 if is_real else 1
        method_crops_dir = crops_path / method

        if not method_crops_dir.exists():
            continue

        img_files = sorted(list(method_crops_dir.glob('*.jpg')))
        print(f'Indexando manifesto para {method}: {len(img_files)} imagens encontradas.')

        for img_p in img_files:
            # Formato: <video_id>_f<frame_idx>.jpg
            v_id = img_p.stem.split('_f')[0]
            if is_real:
                split = real_split_map.get(v_id)
            else:
                split = fake_split_map.get(v_id)

            if split is None:
                continue

            rel_img = f'{method}/{img_p.name}'
            records[split].append({
                'img_name': rel_img,
                'label': label,
                'video_id': v_id,
                'method': method,
                'split': split
            })

    for split in ['train', 'val', 'test']:
        df = pd.DataFrame(records[split])
        out_csv = os.path.join(manifest_dir, f'{split}.csv')
        df.to_csv(out_csv, index=False)
        reais = (df['label'] == 0).sum() if not df.empty else 0
        falsas = (df['label'] == 1).sum() if not df.empty else 0
        print(f'\nManifesto {out_csv}:')
        print(f'  Total: {len(df)} amostras | Reais: {reais} | Falsas: {falsas}')
        if not df.empty and 'method' in df.columns:
            print(f'  Distribuição por método:\n{df["method"].value_counts().to_string()}')


def main():
    parser = argparse.ArgumentParser(
        description='Extração canônica de faces do FaceForensics++ c23.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--ff_root', type=str, default='/media/ssd2/datasets/FaceForensics',
        help='Diretório raiz com os vídeos do FaceForensics++.'
    )
    parser.add_argument(
        '--output_dir', type=str, default='/media/ssd2/datasets/FaceForensics_crops',
        help='Diretório de saída para as faces recortadas.'
    )
    parser.add_argument(
        '--splits_dir', type=str, default='data/ffpp/splits',
        help='Diretório com train.json, val.json e test.json oficiais da TUM.'
    )
    parser.add_argument(
        '--manifest_dir', type=str, default='data/ffpp',
        help='Diretório para salvar os manifestos train.csv, val.csv, test.csv.'
    )
    parser.add_argument(
        '--model_path', type=str, default='data/models/face_detection_yunet_2023mar.onnx',
        help='Caminho para o modelo YuNet ONNX.'
    )
    parser.add_argument(
        '--num_frames', type=int, default=30,
        help='Número de quadros uniformemente amostrados por vídeo (padrão literatura: 30).'
    )
    parser.add_argument(
        '--margin', type=float, default=1.3,
        help='Fator de escala da caixa facial (padrão literatura: 1.3x).'
    )
    parser.add_argument(
        '--image_size', type=int, default=256,
        help='Resolução das faces salvas (256x256 padrão).'
    )
    parser.add_argument(
        '--quality', type=int, default=95,
        help='Qualidade da compressão JPEG (95).'
    )
    parser.add_argument(
        '--workers', type=int, default=16,
        help='Número de processos concorrentes.'
    )
    parser.add_argument(
        '--methods', nargs='+', default=list(DATASET_PATHS.keys()),
        help='Métodos a extrair (original, Deepfakes, Face2Face, FaceSwap, NeuralTextures).'
    )

    args = parser.parse_args()

    print('=' * 75)
    print(' Extração Canônica de Faces: FaceForensics++ (c23)')
    print('=' * 75)
    print(f' Raiz FF++:       {args.ff_root}')
    print(f' Destino Crops:   {args.output_dir}')
    print(f' Modelo YuNet:    {args.model_path}')
    print(f' Quadros/Vídeo:   {args.num_frames}')
    print(f' Margem BBox:     {args.margin}x')
    print(f' Resolução:       {args.image_size}x{args.image_size}')
    print(f' Workers CPU:     {args.workers}')
    print(f' Métodos:         {args.methods}')
    print('=' * 75)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f'Modelo YuNet não encontrado em {args.model_path}')

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Mapeamento de Splits
    real_split_map, fake_split_map = build_split_mapping(args.splits_dir)

    # 2. Tarefas por Método
    tasks = []
    ff_path = Path(args.ff_root)

    for method in args.methods:
        if method not in DATASET_PATHS:
            print(f'Aviso: método desconhecido {method}, ignorando.')
            continue

        method_video_dir = ff_path / DATASET_PATHS[method]
        method_out_dir = Path(args.output_dir) / method
        os.makedirs(method_out_dir, exist_ok=True)

        v_files = sorted(list(method_video_dir.glob('*.mp4')))
        print(f'Método {method:15s}: {len(v_files)} vídeos encontrados em {method_video_dir}')

        for vf in v_files:
            tasks.append((str(vf), str(method_out_dir), args.num_frames, args.margin, args.image_size, args.quality))

    print(f'\nTotal de vídeos para processar em paralelo: {len(tasks)}')

    # 3. Execução Paralela
    total_extracted = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(args.model_path,)
    ) as executor:
        futures = {
            executor.submit(extract_faces_from_video, *task): task[0]
            for task in tasks
        }

        pbar = tqdm(total=len(tasks), desc='Extraindo faces', unit='vid', dynamic_ncols=True)
        for fut in as_completed(futures):
            stem, saved, expected = fut.result()
            total_extracted += saved
            pbar.update(1)
        pbar.close()

    print(f'\nExtração concluída com sucesso! Total de faces processadas: {total_extracted}')

    # 4. Geração dos Manifestos
    print('\nGerando manifestos canônicos de treino, validação e teste...')
    generate_manifests(
        crops_root=args.output_dir,
        manifest_dir=args.manifest_dir,
        real_split_map=real_split_map,
        fake_split_map=fake_split_map
    )
    print('\nProcesso 100% finalizado com sucesso!')


if __name__ == '__main__':
    main()
