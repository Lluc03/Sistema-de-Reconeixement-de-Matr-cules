# Sistema de Reconeixement de Matrícules

## Descripció del Projecte

Aquest projecte implementa un sistema per la lectura dels caràcters de matrícules de cotxes.
L'objectiu principal és d'aprenentatge perquè en cap cas està dissenyada per producció posterior, sinó com a part d'un projecte de la universitat.

## Arquitectura del Sistema

El sistema es divideix en tres etapes principals:

### 1. Detecció de Matrícules
- **Tecnologia**: YOLOv8n
- **Entrenament**: 433 imatges etiquetades
- **Divisió**: 80% entrenament, 20% validació
- **Precisió**: 43/43 deteccions correctes en dades reals

### 2. Segmentació de Caràcters
- **Preprocessament**: Conversió a espai HSV i filtre de color blau per separar la part europea dels caràcters.
- **Binarització**: Mètode d'Otsu per separació caràcter-fons
- **Segmentació**: Detecció de contorns i filtre per relació d'aspecte
- **Efectivitat**: 40/43 segmentacions correctes

### 3. Reconeixement Òptic de Caràcters (OCR)
- **Model**: CNN ResNet34 amb transfer learning
- **Dataset**: Caràcters sintètics generats amb font MESPREG.ttf
- **Caràcters**: 36 classes (dígits 0-9 i consonants)
- **Augmentació**: Rotacions, translacions, ajustos de brillantor i contrast

## Resultats Obtinguts

### Mètriques Principals
- **WER (Word Error Rate)**: 10% (4 errors en 40 matrícules)
- **CER (Character Error Rate)**: 3,57% (10 errors en 280 caràcters)
- **Precisió Global**: 96,43% dels caràcters llegits

Exemple del output d'una matrícula on ha llegit tots els caràcters correctament (A dalt, en format string, es pot veure la predicció del model):
<img width="531" height="281" alt="image" src="https://github.com/user-attachments/assets/f5d8bb93-5c14-4c4e-9d08-bc501eafec96" />

Hi ha més exemples de prediccions a la carpeta output_final

## Tecnologies Utilitzades

- **Python 3.8+**
- **PyTorch** per a models d'aprenentatge automàtic
- **OpenCV** per a processament d'imatges
- **YOLOv8** per a detecció d'objectes
- **scikit-learn** per a avaluació de models

