/*  NAME: Mayura Zadane   DATE: 05/31/2026
    PURPOSE: Run ONCE per feature type to pre-compute features for every image
  in the database. Saves to a CSV file that cbir_query.cpp then uses
  for fast repeated queries
  Usage:
    ./compute_features <image_dir> <feature_type> <output_csv>
For DNN (Task 5): ResNet18_olym.csv IS the pre-computed file —
  you do not need to run compute_features for DNN.
  */

#include <iostream>
#include <vector>
#include<string>
#include <filesystem>
#include <opencv2/opencv.hpp>

#include "features.h"
#include "csv_util.h"

namespace fs = std::filesystem;

int main(int argc, char *argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <image_dir> <feature_type> <output_csv>" << std::endl;
        return 1;
    }
    std::string image_dir = argv[1];
    std::string feature_type = argv[2];
    std::string output_csv = argv[3];

    // Validate feature type
    const std::vector<std::string> valid_features = {"baseline", "rg_hist", "rgb_hist", "spatial_hist", "texture_color", "custom", "hog_lite", "color_moments", "lbp", "combined_adv"};
    if (std::find(valid_features.begin(), valid_features.end(), feature_type) == valid_features.end()) {
        std::cerr << "Invalid feature type: " << feature_type << std::endl;
        std::cerr << "Valid options are: baseline, rg_hist, rgb_hist, spatial_hist, texture_color, custom, hog_lite, color_moments, lbp combined_adv" << std::endl;
        return 1;
    }
    std::cout << "Extracting " << feature_type << std::endl;
    std::cout <<" Source directory: " << image_dir << std::endl;
    std::cout <<" Output CSV: " << output_csv << std::endl;

    int count =0;
    int skipped =0;
    bool first = true;  

    for (const auto &entry : fs::directory_iterator(image_dir)) {
        std::string path = entry.path().string();
        if (!is_valid_image_file(path)) {
            continue; // skip non-image files
        }
        cv::Mat img = cv::imread(path);
        if (img.empty()) {
            std::cerr << "Failed to load image: " << path << std::endl;
            continue; // skip unreadable images
        }

        std::vector<float> features;
        extract_features(img, feature_type, features); // extract features based on specified type
        if (features.empty()) {
            // std::cerr << "No features extracted for image: " << path << std::endl;
            skipped++;
            continue; // skip if feature extraction failed
        }

        // reset_file=1 for the first image to create/overwrite the CSV, then reset_file=0 to append subsequent rows
        append_image_data_csv(const_cast<char*>(output_csv.c_str()), const_cast<char*>(path.c_str()), features, first ? 1 : 0);
        first = false; // after the first image, switch to append mode
        count++;
        if (count % 100 == 0) {
            std::cout << "Processed " << count << " images." << std::endl;
        }  
    }
    std::cout << "Finished processing " << count << " images." << std::endl;
    return 0;
}