/*  NAME: Mayura Zadane   DATE: 05/31/2026
    PURPOSE: Fast Query Using Pre-Computed Feature CSV
    Uses feature vectors saved by compute_features.cpp (or ResNet18_olym.csv
  for DNN) to answer queries WITHOUT loading any images from disk.
  Much faster than cbir.cpp for repeated queries on the same database.

  Usage:
    ./cbir_query <target_image> <features_csv> <feature_type> <metric> <N>*/
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <algorithm>
#include <filesystem>
#include <opencv2/opencv.hpp>

#include "features.h"
#include "csv_util.h"

namespace fs = std::filesystem;

int main(int argc, char *argv[]) {
    if (argc < 6) {
        std::cerr <<
            "\ncbir_query — Fast CBIR via pre-computed CSV\n"
            "============================================\n"
            "Usage:\n"
            "  cbir_query <target> <features_csv> <feature_type> <metric> <N>\n\n"
            "Example:\n"
            "  cbir_query pic.0164.jpg features_rgb.csv rgb_hist hist_intersect 3\n\n";
        return 1;
    }

    const std::string target_path  = argv[1];
    const std::string features_csv = argv[2];
    const std::string feature_type = argv[3];
    const std::string metric       = argv[4];
    const int         N            = std::stoi(argv[5]);

    // Load pre-computed feature CSV
    std::vector<char *> filenames;
    std::vector<std::vector<float>> all_features;
    if (read_image_data_csv(const_cast<char*>(features_csv.c_str()), filenames, all_features, 0) != 0) {
        std::cerr << "Error: could not read CSV: " << features_csv << "\n";
        return 1;
    }
    std::cout << "Loaded " << all_features.size() << " entries from " << features_csv << "\n";

    // Find target's feature vector — match by basename
    std::string target_base = fs::path(target_path).filename().string();
    std::vector<float> target_feat;
    bool found = false;
    for (size_t i = 0; i < filenames.size(); i++) {
        if (fs::path(filenames[i]).filename().string() == target_base) {
            target_feat = all_features[i];
            found = true;
            break;
        }
    }

    // If not in CSV, extract from image directly
    if (!found) {
        std::cout << "Target not in CSV — extracting from image directly.\n";
        cv::Mat target_img = cv::imread(target_path);
        if (target_img.empty()) {
            std::cerr << "Error: cannot load image: " << target_path << "\n";
            return 1;
        }
        extract_features(target_img, feature_type, target_feat);
        if (target_feat.empty()) {
            std::cerr << "Error: feature extraction failed.\n";
            return 1;
        }
    }

    std::cout << "DNN target embedding dim=" << target_feat.size() << "\n";

    // Score all database entries
    struct Match {
        std::string path;
        float dist;
    };
    std::vector<Match> results;

    for (size_t i = 0; i < filenames.size(); i++) {
        if (fs::path(filenames[i]).filename().string() == target_base) continue;
        if (all_features[i].size() != target_feat.size()) continue;
        float d = compute_distance(target_feat, all_features[i],
                                   metric, feature_type);
        results.push_back({std::string(filenames[i]), d});
    }

    std::sort(results.begin(), results.end(),
              [](const Match &a, const Match &b){ return a.dist < b.dist; });

    // Print top-N
    std::cout << "\nTop " << N << " matches:\n";
    int show = std::min(N, (int)results.size());
    for (int i = 0; i < show; i++) {
        std::cout << (i+1) << ". "
                  << results[i].path
                  << "  dist=" << std::fixed << std::setprecision(4)
                  << results[i].dist << "\n";
    }
    return 0;
}