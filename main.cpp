#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono> // Para medir tiempo

using namespace std;

// estructura de los datos
struct Point {
    double x, y;
    int id;
    int clusterID = 0; // 0: no visitado, -1: ruido, >0: Cluster
};

struct Node {
    Point point;
    Node *left = nullptr, *right = nullptr;
    int axis;
    Node(Point pt, int ax) : point(pt), axis(ax) {}
};

// kdtree
class KDTree {
    Node* root = nullptr;
    
    Node* build(vector<Point>& pts, int depth) {
        if (pts.empty()) return nullptr;
        int axis = depth % 2; // 2D
        size_t mid = pts.size() / 2;
        nth_element(pts.begin(), pts.begin() + mid, pts.end(),
            [axis](const Point& a, const Point& b) {
                return (axis == 0) ? a.x < b.x : a.y < b.y;
            });
        Node* node = new Node(pts[mid], axis);
        vector<Point> leftPts(pts.begin(), pts.begin() + mid);
        vector<Point> rightPts(pts.begin() + mid + 1, pts.end());
        node->left = build(leftPts, depth + 1);
        node->right = build(rightPts, depth + 1);
        return node;
    }

    void search(Node* node, const Point& target, double r, vector<int>& ids) {
        if (!node) return;
        double dist = sqrt(pow(node->point.x - target.x, 2) + pow(node->point.y - target.y, 2));
        if (dist <= r) ids.push_back(node->point.id);

        int axis = node->axis;
        double diff = (axis == 0) ? target.x - node->point.x : target.y - node->point.y;
        if (diff - r <= 0) search(node->left, target, r, ids);
        if (diff + r >= 0) search(node->right, target, r, ids);
    }

public:
    KDTree(vector<Point> pts) { root = build(pts, 0); }
    vector<int> query(Point p, double r) {
        vector<int> ids;
        search(root, p, r, ids);
        return ids;
    }
};

// funciones auxiliares
double dist(const Point& a, const Point& b) {
    return sqrt(pow(a.x - b.x, 2) + pow(a.y - b.y, 2));
}

vector<Point> loadCSV(string filename) {
    vector<Point> points;
    ifstream file(filename);
    string line;
    int id = 0;
    while (getline(file, line)) {
        stringstream ss(line);
        string val;
        Point p;
        getline(ss, val, ','); p.x = stod(val);
        getline(ss, val, ','); p.y = stod(val);
        p.id = id++;
        points.push_back(p);
    }
    return points;
}

void saveCSV(const vector<Point>& points, string filename) {
    ofstream file(filename);
    for (const auto& p : points) file << p.x << "," << p.y << "," << p.clusterID << "\n";
    file.close();
}

// dbscan classic
void runDBSCAN_Classic(vector<Point>& points, double eps, int minPts) {
    int clusterIdx = 0;
    int N = points.size();
    
    for (int i = 0; i < N; ++i) {
        if (points[i].clusterID != 0) continue;

        // Búsqueda secuencial de vecinos (Fuerza Bruta)
        vector<int> neighbors;
        for (int j = 0; j < N; ++j) {
            if (dist(points[i], points[j]) <= eps) neighbors.push_back(j);
        }

        if (neighbors.size() < minPts) {
            points[i].clusterID = -1;
        } else {
            clusterIdx++;
            points[i].clusterID = clusterIdx;
            for (size_t k = 0; k < neighbors.size(); ++k) {
                int nIdx = neighbors[k];
                if (points[nIdx].clusterID == -1) points[nIdx].clusterID = clusterIdx;
                if (points[nIdx].clusterID != 0) continue;
                points[nIdx].clusterID = clusterIdx;

                // Búsqueda vecinos del vecino
                vector<int> newNeighbors;
                for (int j = 0; j < N; ++j) {
                    if (dist(points[nIdx], points[j]) <= eps) newNeighbors.push_back(j);
                }

                if (newNeighbors.size() >= minPts) {
                    neighbors.insert(neighbors.end(), newNeighbors.begin(), newNeighbors.end());
                }
            }
        }
    }
}

//dbscan con kdtree
void runDBSCAN_KDTree(vector<Point>& points, double eps, int minPts) {
    // Copia de puntos para construir el árbol (preservando IDs originales)
    KDTree tree(points); 
    int clusterIdx = 0;
    
    for (size_t i = 0; i < points.size(); ++i) {
        if (points[i].clusterID != 0) continue;

        vector<int> neighbors = tree.query(points[i], eps);

        if (neighbors.size() < minPts) {
            points[i].clusterID = -1;
        } else {
            clusterIdx++;
            points[i].clusterID = clusterIdx;
            for (size_t k = 0; k < neighbors.size(); ++k) {
                int nIdx = neighbors[k];
                if (points[nIdx].clusterID == -1) points[nIdx].clusterID = clusterIdx;
                if (points[nIdx].clusterID != 0) continue;
                points[nIdx].clusterID = clusterIdx;

                vector<int> newNeighbors = tree.query(points[nIdx], eps);
                if (newNeighbors.size() >= minPts) {
                    neighbors.insert(neighbors.end(), newNeighbors.begin(), newNeighbors.end());
                }
            }
        }
    }
}

int main() {
    srand(time(0)); 

    struct DatasetConfig { string name; double eps; int minPts; };
    // Ajustamos parámetros para los datos normalizados
    vector<DatasetConfig> datasets = {
        {"circulos.csv",     0.3, 5},
        {"lunas.csv",        0.3, 5},
        {"varied.csv",       0.3, 5},  
        {"aniso.csv",        0.25, 10}, 
        {"blobs.csv",        0.3, 10},
        {"no_structure.csv", 0.3, 5}
    };

    cout << fixed << setprecision(2); 
    cout << "Comparacion de Tiempos (ms):" << endl;
    cout << "Dataset      | Clasico | KDTree | Estado" << endl;
    cout << "-------------|---------|--------|-------" << endl;

    for (auto& ds : datasets) {
        // 1. Carga
        vector<Point> ptsClassic = loadCSV(ds.name);
        vector<Point> ptsKD = ptsClassic; // Copia exacta

        // 2. Ejecutar Clásico
        auto start = chrono::high_resolution_clock::now();
        runDBSCAN_Classic(ptsClassic, ds.eps, ds.minPts);
        auto end = chrono::high_resolution_clock::now();
        long timeClassic = chrono::duration_cast<chrono::milliseconds>(end - start).count();

        // 3. Ejecutar KDTree
        start = chrono::high_resolution_clock::now();
        runDBSCAN_KDTree(ptsKD, ds.eps, ds.minPts);
        end = chrono::high_resolution_clock::now();
        long timeKD = chrono::duration_cast<chrono::milliseconds>(end - start).count();

        // 4. Guardar resultados por separado
        saveCSV(ptsClassic, "classic_" + ds.name);
        saveCSV(ptsKD,    "kdtree_" + ds.name);

        // Mostrar tabla en consola
        cout << left << setw(13) << ds.name 
             << "| " << setw(7) << timeClassic 
             << "| " << setw(6) << timeKD 
             << "| Guardados" << endl;
    }

    return 0;
}