# Rock Paper Scissors CNN

## Progetto finale - Modulo 4 Deep Learning

Questo progetto è stato sviluppato come prova finale del Modulo 4 di Python e Machine Learning.

L'obiettivo è realizzare una rete neurale convoluzionale (CNN) capace di riconoscere i tre gesti del gioco **Sasso, Carta, Forbice** utilizzando il dataset fornito dal corso.

---

## Struttura del progetto

```text
rock-paper-scissors-cnn/
│
├── data/
├── models/
├── outputs/
├── src/
│   ├── data_pipeline.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

Le cartelle **data**, **models** e **outputs** non sono presenti nella repository GitHub perché contengono rispettivamente il dataset, il modello addestrato e i file generati durante l'esecuzione del progetto.

---

## Librerie utilizzate

Per lo sviluppo del progetto sono state utilizzate principalmente:

* TensorFlow / Keras
* NumPy
* Matplotlib
* Scikit-learn

---

## Data augmentation

Per rendere il modello più robusto durante il training ho utilizzato `ImageDataGenerator` applicando:

* normalizzazione delle immagini;
* rotazione;
* spostamento orizzontale;
* shear;
* ribaltamento orizzontale.

In questo modo il modello vede immagini leggermente diverse ad ogni epoca e riesce a generalizzare meglio.

---

## Modello

La rete è composta da:

* 4 livelli convoluzionali (`Conv2D`);
* 4 livelli di `MaxPooling`;
* un livello `Flatten`;
* un livello `Dense` da 512 neuroni con attivazione ReLU;
* livello finale `Softmax` con 3 classi.

Per il training ho utilizzato:

* Optimizer: **RMSprop**
* Loss: **categorical_crossentropy**
* Metrica: **accuracy**

È stata inoltre utilizzata una callback di **EarlyStopping** per interrompere il training quando il modello non migliora più.

---

## Esecuzione

Per addestrare il modello:

```powershell
py src\train.py
```

Per valutare il modello sul test set:

```powershell
py src\evaluate.py
```

Per provare una nuova immagine:

```powershell
py src\predict.py
```

---

## Risultati

Durante le prove il modello ha raggiunto un'accuratezza sul test set di circa **96%**, mostrando buone prestazioni nel riconoscimento delle tre classi.

Le prestazioni migliori sono state ottenute con immagini simili a quelle del dataset. Utilizzando fotografie reali possono verificarsi alcuni errori, soprattutto se lo sfondo è molto diverso da quello usato durante l'addestramento.
È stato effettuato anche un test con una fotografia reale della mano. Il modello ha riconosciuto correttamente il gesto "scissors" con una confidenza dell'86.96%, confermando una buona capacità di generalizzazione anche al di fuori del dataset di addestramento.
---

## Considerazioni finali

Questo progetto mi ha permesso di mettere in pratica gli argomenti studiati nel modulo di Deep Learning, in particolare la costruzione di una CNN, la gestione del dataset con `ImageDataGenerator`, il training del modello e la valutazione delle sue prestazioni.
