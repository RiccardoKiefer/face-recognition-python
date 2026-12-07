import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import time


# PARTE I
#a) definizione di training and test set, lettura delle immagini e trasformazione delle immagini di training in vettori R^(92*112)
#codifiche: m=92, n=112, L dimensione del training set

start_time = time.time()
# path del dataset
dataset_path = os.environ.get("FACE_DATASET_DIR", os.path.join("data", "faces"))

# Definiamo il numero di soggetti e per ciascun soggetto quante immagini mettiamo nel training set e quante nel test set
num_subjects = 40
num_train_images = 5
num_test_images = 5
L = num_subjects * num_train_images

# Creiamo due array vuote dove conservare i dati di training e di test
train_images = np.empty((num_subjects * num_train_images, 92 * 112))
test_images = np.empty((num_subjects * num_test_images, 92 * 112))

# Loop nelle sottocartelle di ciasciun soggeto
for i in range(1, num_subjects + 1):  # valori da 1 a 40 per proprietà di range
    for j in range(1, num_train_images + 1):  # va da 1 a 6
        # Definizione del path dell'immagine correnre
        image_path = os.path.join(dataset_path, "s" + str(i), str(j) + ".pgm")
        # lettura dell'immagine
        img = np.array(plt.imread(image_path), dtype='uint8')
        # immagine trasformata in un vettore in R^(m*n)
        img = img.flatten()
        # immagine conservata nell'array train images (per righe)
        train_images[(i - 1) * num_train_images + (j - 1)] = img

    for j in range(num_train_images + 1, num_train_images + num_test_images + 1):
        image_path = os.path.join(dataset_path, "s" + str(i), str(j) + ".pgm")
        img = np.array(plt.imread(image_path), dtype='uint8')
        img = img.flatten()
        test_images[(i - 1) * num_test_images + (j - 1 - num_train_images)] = img

# b) Calcolo della faccia media sulle immagini di training

mean_face = np.mean(train_images, axis=0)  #

# visualizzazione faccia media
mean_face_img = mean_face.reshape(112, 92)

plt.imshow(mean_face_img, cmap='gray')
plt.title('Mean face')

# c) Sottrazione della media dalle immagini del training set

phi = train_images - mean_face  # dim phi = 240*10304 -> ogni riga corrisponde ad un immagine
C = 1 / L * np.dot(phi.T, phi)  # matrice di covarianza

# d)Calcolo di L autovettori e corrispondenti autovettori della matrice C. Ordinamento degli autovalori in ordine decrescente

eigenvalues, eigenvectors = np.linalg.eig(C)

idx = np.argsort(-eigenvalues)  # indici in ordine decrescente
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print('Highest eigenvalue:{}', format(eigenvalues[0]))

# e) Scegliamo un valore sopra il quale non considerare più gli autovalori di relativo indice
# \\\Per farlo creiamo una soglia che preservi il 95% della varianza totale.

# Calcoliamo la varianza totale come somma degli autovalori
total_variance = np.sum(eigenvalues)

# Calcoliamo la varianza spiegata da ogni autovalore
variance_explained = eigenvalues / total_variance

# Calcoliamo la varianza cumulata spiegata (ovvero come cambia la percentuale di varianza spiegata aggiungendo di volta in volta un autovalore)
cumulative_variance = np.cumsum(variance_explained)

# Decidiamo la soglia e cerchiamo l'indice n più alto nel vettore cumulative variance, ovvero la somma degli autovalori
# di indici nel range(n+1) spiega il 95% della varianza
threshold_var = 0.95
idx = np.argmax(cumulative_variance >= threshold_var)

# Manteniamo gli autovettori i cui autovalori corrispondenti hanno valore maggiore
eigenvalues = eigenvalues[:idx + 1]
eigenvectors = eigenvectors[:, :idx + 1]

# f)proiezione delle facce nel database iniziale
w = np.dot(phi, eigenvectors)


#PARTE 2
# a)Trovare una soglia adatta per la classificazione


# Con prove ed errori:
threshold1 = 10000


# b)prendiamo una nuova immagine f_new (già vettorizzata)

f_new = test_images[0, :]
f_new_image = f_new.reshape(112, 92)
plt.imshow(f_new_image, cmap='gray')

# c)sottrarre la media da f_new

phi_new = f_new - mean_face
# d) proiettiamo phi_new nello spazio delle autofacce

w_new = np.dot(phi_new, eigenvectors)
# e)calcoliamo la minima distanza euclidea eps tra la proiezione di phi_new e le proiezioni del training set

d = np.zeros(len(train_images))
for i in range(len(train_images)):
    d[i] = np.linalg.norm(w_new - w[i, :])

eps = np.min(d)
# f)controlliamo che eps sia minore della soglia per la classificazione e classifichiamo il soggetto

if eps <= threshold1:
    j = np.argmin(eps)
    print("L'immagine più vicina alla nuova immagine è quella numero:", format(j))
else:
    print("L'immagine non è nel dataset")

# Creiamo un dizionario che associa ad ogni soggetto le immagini corrispondenti sia nel training che nel test
dict_train = {}
for i in range(num_subjects):
    dict_train[i + 1] = np.array(range(i * num_train_images, (i + 1) * num_train_images))
dict_test = {}
for i in range(num_subjects):
    dict_test[i + 1] = np.array(range(i * num_test_images, (i + 1) * num_test_images))

# funzione che dato il numero di un'immagine restituisce il soggetto a cui l'immagine appartiene
def get_keys_from_value(d, val):
    return [k for k, v in d.items() if (val in v)]

# si applica la funzione per classificare un soggetto specifico
subject = get_keys_from_value(dict_train, j)

# viene stampato il risultato
print('La faccia appartiene al soggetto {}'.format(str(subject)[1:-1]))

# Applichiamo l'algoritmo a tutto il test set:

# Si centrano i dati togliendo ad ogni valore della colonna la media della colonna stessa
phi_test = test_images - mean_face

# Vettore proiezione delle immagini di test
w_test = np.dot(phi_test, eigenvectors)

# Calcolo delle distanze per ogni vettore del traning set
distances = np.zeros((len(test_images), len(train_images)))

for i in range(len(test_images)):
    for j in range(len(train_images)):
        distances[i, j] = np.linalg.norm(w_test[i, :] - w[j, :])

# Indici delle distanzi minori
min_indices = np.argmin(distances, axis=1)
# Vettore delle varie soglie scelte
threshold_array = np.array([10000, 3000, 800])

accuracy = np.zeros(len(threshold_array))
n_recognized = np.zeros(len(threshold_array))
n_unrecognized = np.zeros(len(threshold_array))

# Funzione che restituisce il numero di classificazioni corrette e salva le immagini che non soddisfano i requisiti di
# classificazione (condizioni all'interno dell'if) ovvero immagini troppo distanti dallo spazio della autofacce o che vemgono
# #attribuite ad un soggeto sbagliato
def corrected_identified(distances, threshold):
    correctly_identified = 0 # Contatore delle immagini correttamente classificate
    unsatisfied_images = []  # Lista delle immagini che non soddisfano i requisiti
    save_directory = os.path.join("results", "unclassified")

    for i in range(len(test_images)):
        if np.min(distances[i]) <= threshold and get_keys_from_value(dict_train, min_indices[i]) == get_keys_from_value(dict_test, i):
            correctly_identified = correctly_identified + 1
        else:
            unsatisfied_images.append(test_images[i])
            save_directory_i = os.path.join(save_directory, str(threshold))
            os.makedirs(save_directory_i, exist_ok=True)  # Create subdirectory if it doesn't exist
            image_path = os.path.join(save_directory_i, f"unsatisfied_image_{i}.png")
            image = Image.fromarray(test_images[i].reshape(112, 92))
            image = image.convert('L')  # Converte in scala di grigio
            image.save(image_path)

    return correctly_identified

correctly_identified = np.zeros(len(threshold_array))

# Loop che calcola la bontà di classificazione al variare del valore di soglia
for i in range(len(threshold_array)):
    threshold = threshold_array[i]
    recognized = distances[np.arange(len(test_images)), min_indices] <= threshold
    n_recognized[i] = np.sum(recognized)
    n_unrecognized[i] = len(test_images) - n_recognized[i]
    correctly_identified[i] = corrected_identified(distances, threshold)

    accuracy[i] = correctly_identified[i]/len(test_images)

# Stampa dei risultati
print('Test thresholds:', threshold_array)
print('Number of people correctly identified in each case:', correctly_identified)
print('Number of recognized test images in each case:', n_recognized)
print('Number of unrecognized test images in each case:', n_unrecognized)
print('Accuracy in each case:', accuracy)

# Barplot dei valori di accuracy al variare della soglia
plt.figure(figsize=(8, 6))
bars = plt.bar(threshold_array, accuracy, width=400)
plt.xlabel('Threshold')
plt.ylabel('Accuracy')
plt.title('Accuracy at Different Thresholds')

# Aggiunge l'altezza del barplot al grafico (valore accuratezza)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height, f'{height:.2f}', ha='center', va='bottom')

# Aggiunge il valore di soglia sul quale ogni istogramma è centrato
for bar, threshold in zip(bars, threshold_array):
    x = bar.get_x() + bar.get_width() / 2
    y = bar.get_height()
    plt.text(x, -0.052, f'{threshold:.0f}', ha='center', va='bottom', color='red')

plt.ylim(0, 1)  # Limiti verticali del grafico

# Salva gli istogrammi
os.makedirs("results", exist_ok=True)
plt.savefig(os.path.join("results", "bar_plot_test5.png"))
plt.show()

print("Runtime was: %s seconds" % (time.time() - start_time))