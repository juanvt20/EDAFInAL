#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cmath>
#include <limits>
#include <random>       
#include <chrono>       // Para medir el tiempo de ejecución 
#include <algorithm>    
#include <map>

using namespace std;
// Estructoras principales

struct Point {
    double x, y;
    int clusterId = -1;
};

// Nodo para el KD-Tree 
struct KDNode {
    Point point;
    int axis; // 0 = x, 1 = y
    KDNode *left = nullptr;
    KDNode *right = nullptr;

    KDNode(const Point& p, int ax) : point(p), axis(ax) {}
};

// Funciones

// Calcula la distancia euclidiana cuadrática
double distanceSquared(const Point& p1, const Point& p2) {
    return (p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y);
}

// Carga puntos desde el archivo CSV 
vector<Point> loadCSV(const string& filename, int n) {
    vector<Point> points;
    ifstream file(filename);
    string line;
    
    // Omitir cabecera
    getline(file, line); 

    while (getline(file, line) && points.size() < n) {
        stringstream ss(line);
        string value;
        Point p;
        
        getline(ss, value, ',');
        p.x = stod(value);
        
        getline(ss, value, ',');
        p.y = stod(value);
        
        points.push_back(p);
    }
    return points;
}

// Guarda los resultados para visualización 
void saveResults(const vector<Point>& points, const vector<Point>& centroids, const string& filename) {
    ofstream file(filename);
    
    // Escribir puntos
    file << "x,y,clusterId,isCentroid\n";
    for (const auto& p : points) {
        file << p.x << "," << p.y << "," << p.clusterId << ",0\n";
    }
    // Escribir centroides
    for (size_t i = 0; i < centroids.size(); ++i) {
        file << centroids[i].x << "," << centroids[i].y << "," << i << ",1\n";
    }
}

// Implementacion del KD-Tree

class KDTree {
private:
    KDNode* root;

    // Comparador para ordenar puntos
    struct PointComparator {
        int axis;
        PointComparator(int ax) : axis(ax) {}
        bool operator()(const Point& p1, const Point& p2) const {
            return (axis == 0) ? (p1.x < p2.x) : (p1.y < p2.y);
        }
    };

    KDNode* build(vector<Point>& points, int depth) {
        if (points.empty()) {
            return nullptr;
        }

        int axis = depth % 2; // 2 dimensiones
        size_t medianIdx = points.size() / 2;

        // Encontrar el punto mediano en el eje actual
        nth_element(points.begin(), points.begin() + medianIdx, points.end(), PointComparator(axis));
        Point medianPoint = points[medianIdx];

        KDNode* node = new KDNode(medianPoint, axis);
        
        vector<Point> leftPoints(points.begin(), points.begin() + medianIdx);
        vector<Point> rightPoints(points.begin() + medianIdx + 1, points.end());

        node->left = build(leftPoints, depth + 1);
        node->right = build(rightPoints, depth + 1);

        return node;
    }

    void nearest(KDNode* node, const Point& target, KDNode*& bestNode, double& bestDist) {
        if (node == nullptr) {
            return;
        }

        double d = distanceSquared(node->point, target);
        if (d < bestDist) {
            bestDist = d;
            bestNode = node;
        }

        // Decidir a qué subárbol ir
        double dx = (node->axis == 0) ? (target.x - node->point.x) : (target.y - node->point.y);
        KDNode* nearBranch = (dx < 0) ? node->left : node->right;
        KDNode* farBranch = (dx < 0) ? node->right : node->left;

        nearest(nearBranch, target, bestNode, bestDist);

        // Verificar si necesitamos revisar el otro subárbol
        if (dx * dx < bestDist) {
            nearest(farBranch, target, bestNode, bestDist);
        }
    }

    void deleteTree(KDNode* node) {
        if (node) {
            deleteTree(node->left);
            deleteTree(node->right);
            delete node;
        }
    }

public:
    KDTree() : root(nullptr) {}
    ~KDTree() {
        deleteTree(root);
    }

    // Construye el árbol a partir de los k centroides
    void buildTree(const vector<Point>& points) {
        deleteTree(root);
        vector<Point> modifiablePoints = points;
        root = build(modifiablePoints, 0);
    }

    // Encuentra el centroide más cercano
    Point findNearestNeighbor(const Point& target) {
        if (root == nullptr) {
            throw runtime_error("Arbol KD vacio");
        }
        KDNode* bestNode = root;
        double bestDist = distanceSquared(root->point, target);
        nearest(root, target, bestNode, bestDist);
        return bestNode->point;
    }
};

// algoritmos k-Means

//Fuerza Bruta 
void kmeans_bruteforce(int k, vector<Point>& points, vector<Point>& centroids) {
    bool changed = true;
    while (changed) { 
        changed = false;

        // fuerza bruta
        for (auto& p : points) {
            double minDist = numeric_limits<double>::max();
            int newClusterId = -1;
            for (int i = 0; i < k; ++i) {
                double dist = distanceSquared(p, centroids[i]);
                if (dist < minDist) {
                    minDist = dist;
                    newClusterId = i;
                }
            }
            if (p.clusterId != newClusterId) {
                p.clusterId = newClusterId;
                changed = true;
            }
        }

        // Recalcular centroides
        vector<Point> newCentroids(k, {0.0, 0.0});
        vector<int> clusterCounts(k, 0);
        for (const auto& p : points) {
            newCentroids[p.clusterId].x += p.x;
            newCentroids[p.clusterId].y += p.y;
            clusterCounts[p.clusterId]++;
        }
        for (int i = 0; i < k; ++i) {
            if (clusterCounts[i] > 0) {
                centroids[i].x = newCentroids[i].x / clusterCounts[i];
                centroids[i].y = newCentroids[i].y / clusterCounts[i];
            }
        }
    }
}

//KD-Tree 
void kmeans_kdtree(int k, vector<Point>& points, vector<Point>& centroids) {
    KDTree tree;
    bool changed = true;
    while (changed) {
        changed = false;
        
        // Construir el KD-Tree con los k centroides actuales
        vector<Point> centroidPoints = centroids;
        for(size_t i = 0; i < centroidPoints.size(); ++i) {
             centroidPoints[i].clusterId = i; // Almacenamos el ID original
        }
        tree.buildTree(centroidPoints);

        // Asignar cada punto usando el KD-Tree
        for (auto& p : points) {
            Point nearestCentroid = tree.findNearestNeighbor(p);
            if (p.clusterId != nearestCentroid.clusterId) {
                p.clusterId = nearestCentroid.clusterId;
                changed = true;
            }
        }

        // Recalcular centroides 
        vector<Point> newCentroids(k, {0.0, 0.0});
        vector<int> clusterCounts(k, 0);
        for (const auto& p : points) {
            newCentroids[p.clusterId].x += p.x;
            newCentroids[p.clusterId].y += p.y;
            clusterCounts[p.clusterId]++;
        }
        for (int i = 0; i < k; ++i) {
            if (clusterCounts[i] > 0) {
                centroids[i].x = newCentroids[i].x / clusterCounts[i];
                centroids[i].y = newCentroids[i].y / clusterCounts[i];
            }
        }
    }
}

int main() {
    /*//Ejecucion b:
    //Parámetros 
    int k = 18;
    int n = 2400;
    string dataFile = "data2k.csv";

    // Carga los primeros 'n' puntos 
    vector<Point> allPoints = loadCSV(dataFile, n);

    for (int iteration = 1; iteration <= 10; ++iteration) {
        cout << "=== EJECUCION " << iteration << " ===" << endl;

        // Ejecución con Fuerza Bruta 
        vector<Point> points_brute = allPoints; // Copia para esta ejecución
        vector<Point> centroids_brute(k);
        
        // Inicializar centroides aleatorios 
        srand(time(0) + iteration); // Diferente semilla para cada iteración
        for (int i = 0; i < k; ++i) {
            centroids_brute[i] = points_brute[rand() % n];
        }
        auto start_brute = chrono::high_resolution_clock::now();
        kmeans_bruteforce(k, points_brute, centroids_brute);
        auto end_brute = chrono::high_resolution_clock::now();
        chrono::duration<double, milli> time_brute = end_brute - start_brute;

        cout << "--- k-Means Fuerza Bruta ---" << endl;
        cout << "k = " << k << ", n = " << n << endl;
        cout << "Tiempo de ejecucion: " << time_brute.count() << " ms\n" << endl;
        
        string filename_brute = "results_brute" + to_string(iteration) + ".csv";
        saveResults(points_brute, centroids_brute, filename_brute);


        //Ejecución con KD-Tree
        vector<Point> points_kdtree = allPoints; // Copia para esta ejecución
        vector<Point> centroids_kdtree(k);

        centroids_kdtree = centroids_brute; // usa los mismos centroidos para que sea esto no afecte el tiempo de ejecucion

        auto start_kdtree = chrono::high_resolution_clock::now();
        kmeans_kdtree(k, points_kdtree, centroids_kdtree);
        auto end_kdtree = chrono::high_resolution_clock::now();
        chrono::duration<double, milli> time_kdtree = end_kdtree - start_kdtree;

        cout << "--- k-Means KD-Tree ---" << endl;
        cout << "k = " << k << ", n = " << n << endl;
        cout << "Tiempo de ejecucion: " << time_kdtree.count() << " ms\n" << endl;
        
        string filename_kdtree = "results_kdtree" + to_string(iteration) + ".csv";
        saveResults(points_kdtree, centroids_kdtree, filename_kdtree);

        cout << "Archivos guardados: " << filename_brute << " y " << filename_kdtree << endl;
        cout << "=================================" << endl << endl;
    }*/

   //Ejecucion c:
   // Parámetros
    vector<int> ks = {5, 15, 25, 50, 75};
    vector<int> ns = {1000, 1150, 1300, 1450, 1600, 1750, 1900, 2050, 2200, 2400};
    string dataFile = "data2k.csv";

    // Resultados de tiempos
    for (int k : ks) {
        cout << "===== ANALISIS PARA k = " << k << " =====" << endl;

        // Cargar todos los puntos una sola vez (2400)
        vector<Point> allPointsFull = loadCSV(dataFile, 2400);

        // Generar centroides iniciales UNA SOLA VEZ para este k
        vector<Point> initialCentroids(k);
        srand(time(0) + k); // semilla dependiente de k
        for (int i = 0; i < k; ++i) {
            initialCentroids[i] = allPointsFull[rand() % allPointsFull.size()];
        }

        // Archivo CSV para este valor de k
        string csvFile = "tiempos_k" + to_string(k) + ".csv";
        ofstream csv(csvFile);
        csv << "n,time_bruteforce,time_kdtree\n";

        // Iterar sobre los tamaños de muestra n
        for (int n : ns) {
            cout << "--- n = " << n << " ---" << endl;

            // Tomar los primeros n puntos
            vector<Point> subsetPoints(allPointsFull.begin(), allPointsFull.begin() + n);

            // Fuerza bruta
            vector<Point> points_brute = subsetPoints;
            vector<Point> centroids_brute = initialCentroids; // mismos centroides iniciales

            auto start_brute = chrono::high_resolution_clock::now();
            kmeans_bruteforce(k, points_brute, centroids_brute);
            auto end_brute = chrono::high_resolution_clock::now();
            chrono::duration<double, milli> time_brute = end_brute - start_brute;

            // KD-Tree 
            vector<Point> points_kdtree = subsetPoints;
            vector<Point> centroids_kdtree = initialCentroids; // mismos centroides

            auto start_kdtree = chrono::high_resolution_clock::now();
            kmeans_kdtree(k, points_kdtree, centroids_kdtree);
            auto end_kdtree = chrono::high_resolution_clock::now();
            chrono::duration<double, milli> time_kdtree = end_kdtree - start_kdtree;

            // Mostrar resultados en consola
            cout << "Tiempo (brute-force): " << time_brute.count() << " ms" << endl;
            cout << "Tiempo (kd-tree): " << time_kdtree.count() << " ms" << endl;

            // Guardar en CSV
            csv << n << "," << time_brute.count() << "," << time_kdtree.count() << "\n";
        }

        csv.close();
        cout << "Archivo generado: " << csvFile << endl;
        cout << "===========================================" << endl << endl;
    }

   /*// Ejecución (d):

    vector<int> ks = {5, 15, 25, 50, 75, 100, 125, 150, 200};
    vector<int> ns = {1000, 1450, 1900, 2400};
    string dataFile = "data2k.csv"; // Archivo con al menos 2400 puntos

    // Cargar todos los puntos una sola vez
    vector<Point> allPointsFull = loadCSV(dataFile, 2400);

    for (int n : ns) {
        cout << "===== ANALISIS PARA n = " << n << " =====" << endl;

        // Tomar los primeros n puntos
        vector<Point> subsetPoints(allPointsFull.begin(), allPointsFull.begin() + n);

        // Archivo CSV para este valor de n
        string csvFile = "tiempos_n" + to_string(n) + ".csv";
        ofstream csv(csvFile);
        csv << "k,time_bruteforce,time_kdtree\n";

        for (int k : ks) {
            cout << "--- k = " << k << " ---" << endl;

            // Generar centroides iniciales una sola vez para este (n, k)
            vector<Point> initialCentroids(k);
            srand(time(0) + k + n); // semilla dependiente de k y n
            for (int i = 0; i < k; ++i) {
                initialCentroids[i] = subsetPoints[rand() % subsetPoints.size()];
            }

            // Fuerza bruta
            vector<Point> points_brute = subsetPoints;
            vector<Point> centroids_brute = initialCentroids;

            auto start_brute = chrono::high_resolution_clock::now();
            kmeans_bruteforce(k, points_brute, centroids_brute);
            auto end_brute = chrono::high_resolution_clock::now();
            chrono::duration<double, milli> time_brute = end_brute - start_brute;

            // KD-Tree
            vector<Point> points_kdtree = subsetPoints;
            vector<Point> centroids_kdtree = initialCentroids;

            auto start_kdtree = chrono::high_resolution_clock::now();
            kmeans_kdtree(k, points_kdtree, centroids_kdtree);
            auto end_kdtree = chrono::high_resolution_clock::now();
            chrono::duration<double, milli> time_kdtree = end_kdtree - start_kdtree;

            // Mostrar resultados en consola
            cout << "Tiempo (brute-force): " << time_brute.count() << " ms" << endl;
            cout << "Tiempo (kd-tree): " << time_kdtree.count() << " ms" << endl;

            // Guardar en CSV
            csv << k << "," << time_brute.count() << "," << time_kdtree.count() << "\n";
        }

        csv.close();
        cout << "Archivo generado: " << csvFile << endl;
        cout << "===========================================" << endl << endl;
    }*/

    return 0;
}