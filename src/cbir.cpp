/*NAME: Mayura Zadane   DATE: 05/31/2026
  PURPOSE:  CBIR Project: All-in-One Query Program
  Handles Tasks 1-7, Task 6 (DNN vs Classic comparison),
  Extension 1 (benchmark)
  */
#include "features.h"
#include "csv_util.h"

#include <filesystem>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <algorithm>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;


// Shared typs
struct Match {
    std::string filepath;
    float distance;
    std::string basename() const {
        return fs::path(filepath).filename().string();
    }
};

bool cmp_asc(const Match &a, const Match &b) {
    return a.distance < b.distance;
}

// Function to print top-N results
void print_top_n(const std::vector<Match> &matches, int N, const std::string &label = "") {
    if (!label.empty()) {
        std::cout << label <<"\n"; 
    }
    int show = std::min(N, (int)matches.size());
    for(int i=0; i < show; i++) {
        std::cout <<(i+1) << ". " << matches[i].filepath << "dist=" << std::fixed << std::setprecision(4) << matches[i].distance <<"\n";
    }
}

/* Load DNN embeddings from CSV File
    Read ResNet18 file in two parallel vectors. The CSV has basename only - no directory prefix.
*/
bool load_dnn_csv(const std::string &csv_path, std::vector<char *> &fnames, std::vector<std::vector<float>> &embs) {
    if (read_image_data_csv(const_cast<char*>(csv_path.c_str()), fnames, embs, 0) !=0) {
        std::cerr <<"Error loading DNN CSV " << csv_path <<"\n";
        return false;
    }
    std::cout <<"DNN Loaded" << embs.size() << "embeddings from " << csv_path;
    return true;
}


/*Find DNN Embeddings
    Looks up for taget image's embedding*/
static bool find_dnn_embedding(const std::string &target_path, const std::vector<char *> &fnames, const std::vector<std::vector<float>> &embs, std::vector<float> &target_emb) {
    // The CSV stores only basenames (e.g. "pic.0893.jpg"), so we match by
    // extracting the basename from the full target path.
    std::string tbase = fs::path(target_path).filename().string();
    for (size_t i = 0; i < fnames.size(); i++) {
        if (fs::path(fnames[i]).filename().string() == tbase) {
            target_emb = embs[i];
            return true;
        }
    }
    std::cerr << "Error: '" << tbase << "' not found in the DNN CSV.\n";
    std::cerr << " The CSV stores basenames only (e.g. pic.0893.jpg).\n";
    std::cerr << " Verify the target filename matches a row in the CSV.\n";
    return false;
}
 
// EXECUTION MODE A: Standard query (Tasks 1-5, 7, Ext1 feature types) 
/*
  run_standard_query
  ------------------
  For DNN (Task 5):
    Reads all 512-d embeddings from the CSV, finds the target's embedding
    by basename match, computes cosine distance to every other embedding,
    returns sorted results.
 
  For all classic features:
    Loads the target image, extracts its feature vector, then iterates
    every image in image_dir, extracts the same feature, computes distance,
    and stores the result.
 
  Returns the full sorted list; caller slices to top-N.
*/
static std::vector<Match> run_standard_query(const std::string &target_path, const std::string &image_dir, const std::string &feature_type, const std::string &distance_metric, const std::string &csv_path) {
    std::vector<Match> results;
    std::string target_base = fs::path(target_path).filename().string();
 
    // DNN path (Task 5) 
    if (feature_type == "dnn") {
        if (csv_path.empty()) {
            std::cerr << "DNN requires a CSV file as argument 6.\n"
                      << " Usage: ./cbir <target> <dir> dnn cosine <N> <dnn_csv>\n";
            return results;
        }
        std::vector<char *> fnames;
        std::vector<std::vector<float>> embs;
        if (!load_dnn_csv(csv_path, fnames, embs)) {
            return results;
        }

        std::vector<float> target_emb;
        if (!find_dnn_embedding(target_path, fnames, embs, target_emb)) {
            return results;
        }
            
        std::cout << "[DNN] Target embedding dim=" << target_emb.size() << "\n";
 
        for (size_t i = 0; i < fnames.size(); i++) {
            if (fs::path(fnames[i]).filename().string() == target_base) {
                continue;
            }
            float d = cosine_distance(target_emb, embs[i]);
            // Reconstruct full path: image_dir + "/" + basename from CSV
            std::string full = image_dir + "/" + fs::path(fnames[i]).filename().string();
            results.push_back({full, d});
        }
 
    // Classic feature path
    } else {
        cv::Mat target_img = cv::imread(target_path);
        if (target_img.empty()) {
            std::cerr << "Cannot load target image: " << target_path << "\n";
            return results;
        }
 
        std::vector<float> target_feat;
        extract_features(target_img, feature_type, target_feat);
        if (target_feat.empty()) {
            std::cerr << "Feature extraction failed for type: " << feature_type << "\n";
            return results;
        }
        std::cout << "Feature type: " << feature_type << "  dims=" << target_feat.size() << "\n";
 
        for (const auto &entry : fs::directory_iterator(image_dir)) {
            std::string path = entry.path().string();
            if (!is_valid_image_file(path)) {
                continue;
            }
            // Skip the target itself — self-distance would always be 0
            if (fs::path(path).filename().string() == target_base) {
                continue;
            } 
 
            cv::Mat db_img = cv::imread(path);
            if (db_img.empty()) {
                continue;
            }
 
            std::vector<float> db_feat;
            extract_features(db_img, feature_type, db_feat);
            if (db_feat.empty() || db_feat.size() != target_feat.size()) {
                continue;
            }
 
            float d = compute_distance(target_feat, db_feat, distance_metric, feature_type);
            results.push_back({path, d});
        }
    }
 
    std::sort(results.begin(), results.end(), cmp_asc);
    return results;
}
 
// MODE B: Task 6 — DNN vs Classic side-by-side comparison
/*
  Runs two independent queries on the same target image:
    1. DNN:     512-d ResNet18 embedding + cosine distance
    2. Classic: any user-chosen feature type + appropriate metric
 
  Prints a side-by-side table, overlap analysis, and tagged match lists
  that display_results.py --mode compare uses for the two-row image grid.
*/
static void run_task6_compare(const std::string &target_path, const std::string &image_dir, const std::string &classic_feature, int N, const std::string &dnn_csv) {
    std::cout << "  TASK 6: DNN Embeddings vs Classic Features\n";
    std::cout << "  Target:  "
              << fs::path(target_path).filename().string() << "\n";
    std::cout << "  Classic: " << classic_feature << "\n";
 
    // Determine the right distance metric for the chosen classic feature
    std::string classic_metric = "hist_intersect";   // default
    if (classic_feature == "baseline")      classic_metric = "ssd";
    if (classic_feature == "spatial_hist")  classic_metric = "combined";
    if (classic_feature == "texture_color") classic_metric = "combined";
    if (classic_feature == "color_moments") classic_metric = "ssd";
    if (classic_feature == "combined_adv")  classic_metric = "ssd";
 
    // Run both queries
    std::cout << "--- Running DNN query ---\n";
    auto dnn_res = run_standard_query(
            target_path, image_dir, "dnn", "cosine", dnn_csv);
 
    std::cout << "--- Running classic query (" << classic_feature << ") ---\n";
    auto cls_res = run_standard_query(target_path, image_dir, classic_feature, classic_metric, "");
 
    if (dnn_res.empty() || cls_res.empty()) {
        std::cerr << "One or both queries returned no results.\n";
        return;
    }
 
    // Side-by-side comparison table
    int n   = std::min(N, (int)std::min(dnn_res.size(), cls_res.size()));
    int col = 32;
    std::cout << "\n"
              << std::left << std::setw(6)  << "Rank"
              << std::setw(col) << "DNN (ResNet18, cosine)"
              << std::setw(10) << "Dist"
              << std::setw(col) << ("Classic: " + classic_feature)
              << std::setw(10) << "Dist" << "\n";
    std::cout << std::string(58 + col * 2, '-') << "\n";
    for (int i = 0; i < n; i++)
        std::cout << std::setw(6)  << (i + 1)
                  << std::setw(col) << dnn_res[i].basename()
                  << std::setw(10) << std::fixed << std::setprecision(4)
                                   << dnn_res[i].distance
                  << std::setw(col) << cls_res[i].basename()
                  << std::setw(10) << std::fixed << std::setprecision(4)
                                   << cls_res[i].distance << "\n";
 
    // Overlap analysis
    int overlap = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (dnn_res[i].basename() == cls_res[j].basename()) {
                overlap++; break;
            }
    std::cout << "\nShared results in top-" << N << ": "
              << overlap << "  (" << (100.0f * overlap / N) << "% agreement)\n";
 
    // DNN-only and Classic-only highlights
    std::cout << "\nIn DNN top-" << N << " but NOT in Classic top-" << N << ":\n";
    for (int i = 0; i < n; i++) {
        bool found = false;
        for (int j = 0; j < n; j++)
            if (dnn_res[i].basename() == cls_res[j].basename()) {
                found = true; break;
            }
        if (!found)
            std::cout << "  " << dnn_res[i].basename()
                      << "  dist=" << dnn_res[i].distance << "\n";
    }
    std::cout << "\nIn Classic top-" << N << " but NOT in DNN top-" << N << ":\n";
    for (int i = 0; i < n; i++) {
        bool found = false;
        for (int j = 0; j < n; j++)
            if (cls_res[i].basename() == dnn_res[j].basename()) {
                found = true; break;
            }
        if (!found)
            std::cout << "  " << cls_res[i].basename()
                      << "  dist=" << cls_res[i].distance << "\n";
    }
 
    // Tagged blocks parsed by display_results.py --mode compare
    std::cout << "\n=== DNN_MATCHES ===\n";
    for (int i = 0; i < n; i++) std::cout << dnn_res[i].filepath << "\n";
    std::cout << "=== CLASSIC_MATCHES ===\n";
    for (int i = 0; i < n; i++) std::cout << cls_res[i].filepath << "\n";
    std::cout << "=== END_MATCHES ===\n";
}
 
//MAIN FUNCTION
int main(int argc, char *argv[]) {
 
    // Minimum: target, dir, feature/mode, metric/classic, N
    if (argc < 6) {
        std::cerr <<
            "\nCBIR — Content-Based Image Retrieval\n"
            "======================================\n"
            "Usage:\n"
            "  Standard:    ./cbir <target> <dir> <feature> <metric> <N>\n"
            "  DNN Task 5:  ./cbir <target> <dir> dnn cosine <N> <dnn_csv>\n"
            "  Task 6:      ./cbir <target> <dir> compare <classic> <N> <dnn_csv>\n"
            "  Benchmark:   ./cbir <target> <dir> benchmark - <N>\n\n"
            "Feature types:\n"
            "  baseline  rg_hist  rgb_hist  spatial_hist  texture_color\n"
            "  dnn  custom  hog_lite  color_moments  lbp  combined_adv\n\n"
            "Distance metrics:\n"
            "  ssd  hist_intersect  cosine  combined\n\n";
            /*"Examples:\n"
            "  ./cbir pic.1016.jpg /data/olympus baseline ssd 3\n"
            "  ./cbir pic.0164.jpg /data/olympus rg_hist hist_intersect 3\n"
            "  ./cbir pic.0893.jpg /data/olympus dnn cosine 3 ResNet18_olym.csv\n"
            "  ./cbir pic.1072.jpg /data/olympus compare texture_color 5 ResNet18_olym.csv\n"
            "  ./cbir pic.0535.jpg /data/olympus benchmark - 5\n\n"; */
        return 1;
    }
 
    const std::string target      = argv[1];
    const std::string img_dir     = argv[2];
    const std::string mode_or_feat= argv[3];   // feature type OR "compare" OR "benchmark"
    const std::string arg4        = argv[4];   // metric OR classic feature name OR "-"
    const int         N           = std::stoi(argv[5]);
    const std::string csv_arg     = (argc >= 7) ? argv[6] : "";
 
    //  Dispatch 
    if (mode_or_feat == "compare") {
        // Task 6
        if (csv_arg.empty()) {
            std::cerr << "Task 6 requires the DNN CSV as argument 6.\n"
                      << "  Usage: ./cbir <target> <dir> compare <classic_feat>"
                         " <N> <dnn_csv>\n";
            return 1;
        }
        run_task6_compare(target, img_dir, arg4, N, csv_arg);
 
    } else if (mode_or_feat == "benchmark") {
        // Extension 1 full benchmark
        run_feature_benchmark(target, img_dir, N);
 
    } else {
        // Standard query — Tasks 1-5, 7, and individual Ext1 feature types
        const std::string feature_type    = mode_or_feat;
        const std::string distance_metric = arg4;
 
        std::cout << "\nCBIR Query\n";
        std::cout << " Target: " << target << "\n";
        std::cout << " Feature: " << feature_type << "\n";
        std::cout << " Metric: " << distance_metric << "\n";
        std::cout << " Top-N: " << N << "\n\n";
 
        auto results = run_standard_query(
                target, img_dir, feature_type, distance_metric, csv_arg);
 
        if (results.empty()) {
            std::cerr << "No results returned. Check target path and image_dir.\n";
            return 1;
        }
        print_top_n(results, N, "Top " + std::to_string(N) + " matches:");
    }
    return 0;
}