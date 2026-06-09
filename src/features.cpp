/* NAME: Mayura Zadane   DATE: 05/31/2026
   PURPOSE: Complete Feature Implementation
   It implements every feature type and distance matrix used across all tasks (1-7)*/

#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <iomanip>
#include <functional>

#include "features.h"
#include "csv_util.h"
#include <filesystem>

namespace fs = std::filesystem;

// Internal helper functions
static void normalize_histogram(std::vector<float> &hist) {
    float total = 0.0f;
    for (float v:hist) {  // sum all values in the histogram
        total += v;
    }
    if (total > 0) {  // if total is greater than zero, normalize each bin by dividing by the total count
        for (float &v:hist) {
            v /= total;
        }
    }
}


bool is_valid_image_file(const std::string &path) {
    auto dot = path.rfind('.');  // find last dot for extension
    if (dot == std::string::npos) {
        return false; // No extension
    }
    std::string ext = path.substr(dot + 1);  // get extension without dot
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);  // convert to lowercase for case-insensitive comparison
    return (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp");
}


/* Extract Features 
    Maps the feature_type string to the correct extraction function. Adding a new feature type here automatically makes it available in 
    cbir.cpp, cbir_query.cpp, and the benchmark — no other files need to change.
*/
void extract_features(const cv::Mat &img, const std::string &feature_type, std::vector<float> &feat) {
    if (feature_type == "baseline") {
        extract_baseline_feature(img, feat);
    }
    else if (feature_type == "rg_hist") {
        extract_rg_histogram(img, feat);
    }
    else if (feature_type == "rgb_hist") {
        extract_rgb_histogram(img, feat);
    }
    else if (feature_type == "spatial_hist") {
        extract_spatial_histogram(img, feat);
    }
    else if (feature_type == "texture_color") {
        extract_texture_color_feature(img, feat);
    }
    else if (feature_type == "custom") {
        extract_custom_feature(img, feat);
    }
    else if (feature_type == "hog_lite") {
        extract_hog_lite(img, feat, 8, 9);
    }
    else if (feature_type == "color_moments") {
        extract_color_moments(img, feat);
    }
    else if (feature_type == "lbp") {
        extract_lbp_texture(img, feat, true);
    }
    else if (feature_type == "combined_adv") {
        extract_combined_advanced(img, feat);
    }
    else {
        std::cerr << "Unknown feature type: " << feature_type << std::endl;
        feat.clear();
    }
}

/* Compute Distance */
float compute_distance(const std::vector<float> &a, const std::vector<float> &b, const std:: string &distance_metric, const std::string &feature_type) {
    if (distance_metric == "ssd") {
        return ssd_distance(a,b);
    }
    if (distance_metric == "hist_intersection") {
        return histogram_intersection_distance(a,b);
    }
    if (distance_metric == "cosine") {
        return cosine_distance(a,b);
    }
    if (distance_metric == "combined") {
        // Split vector in half - two equal sub-histograms
        // works for spatial histogram and texture color features, which are the only ones with two sub-parts
        if (b.size() < 2) {
            return ssd_distance(a,b); // fallback to ssd if not enough values to split
        }
        size_t mid = b.size() / 2;
        std::vector<float> a1(a.begin(), a.begin() + mid);
        std::vector<float> b1(b.begin(), b.begin() + mid);
        std::vector<float> a2(a.begin() + mid, a.end());
        std::vector<float> b2(b.begin() + mid, b.end());
        float d1 = histogram_intersection_distance(a1, b1); // color/spatial part
        float d2 = cosine_distance(a2, b2); // texture part 
        return combined_distance({d1, d2}, {0.5f, 0.5f}); // equal weights
    }
    // default fallback
    return histogram_intersection_distance(a,b);
}


// TASK 1-7: Feature Extraction
// TASK-1: 7x7 centre patch (147 floats)
void extract_baseline_feature(const cv::Mat &img, std::vector<float> &feat) {
    feat.clear();
    int cx = img.cols / 2;   // centre column
    int cy = img.rows / 2;   // centre row
    // 7 rows x 7 columns centred at (cx, cy)
    // Output: 7x7x3 = 143 floats, range 0-255, not normalized (ssd is used for distance)
    for (int r = cy-3; r <= cy+3; r++) {
        for (int c = cx-3; c <= cx+3; c++) {
            cv::Vec3b px = img.at<cv::Vec3b>(r,c);
            feat.push_back((float)px[0]);  //Blue
            feat.push_back((float)px[1]);  //Green  
            feat.push_back((float)px[2]);  //Red
        }
    }
}

// Task-2: rg-chromaticity 2D histogram (bins² floats)
void extract_rg_histogram(const cv::Mat &img, std::vector<float> &feat, int bins) {
    feat.clear();  // initialize empty histogram with all zeros
    feat.resize(bins *bins, 0.0f);  // bins xbins 2D histigram stored flattened as 1D vector

    for (int r=0; r < img.rows; r++) {
        for (int c=0; c < img.cols; c++) {
            cv::Vec3b px = img.at<cv::Vec3b> (r,c);
            float B = px[0], G = px[1], R = px[2];
            float sum = R + G + B;
            if (sum < 1.0f) {
                continue; // skip black pixels to avoid division by zero and noise in chromaticity
            }
            float r_chroma = R / sum;    // rg chromaticity, r component
            float g_chroma = G / sum;   // rg chromaticity, g component
            int r_bin = static_cast<int>(r_chroma * bins);   // bin index for r chromaticity
            int g_bin = static_cast<int>(g_chroma * bins);  // bin index for g chromaticity
            r_bin = std::max(0, std::min(r_bin, bins - 1));  // ensure bin index is within [0, bins-1]
            g_bin = std::max(0, std::min(g_bin, bins - 1));    // ensure bin index is within [0, bins-1]
            feat[g_bin * bins + r_bin] += 1.0f;   // increment count for this (r_bin, g_bin) pair
        }
    }
    normalize_histogram(feat);  // convert counts to probabilities
}

// Task-2 alt: RGB 3D histogram (bins³ floats)
void extract_rgb_histogram(const cv::Mat &img, std::vector<float> &feat, int bins) {
    feat.clear(); // initialize empty histogram with all zeros
    feat.resize(bins * bins * bins, 0.0f); // bins xbins xbins 3D histogram stored flattened as 1D vector

    for (int r=0; r < img.rows; r++) {
        for (int c=0; c < img.cols; c++) {
            cv::Vec3b px = img.at<cv::Vec3b> (r,c); // pixel value at (r,c)
            int bB = std::min((int)(px[0] * bins /256), bins - 1); // bin index for Blue channel
            int bG = std::min((int)(px[1] * bins /256), bins - 1); // bin index for Green channel
            int bR = std::min((int)(px[2] * bins /256), bins - 1); // bin index for Red channel
            feat[bR * bins * bins + bG * bins + bB] += 1.0f; // increment count for this (bR, bG, bB) bin
        }
    }
    normalize_histogram(feat); // convert counts to probabilities
}


// Task-3: Top-bottom spatial histograms 
void extract_spatial_histogram(const cv::Mat &img, std::vector<float> &feat, int bins) {
    feat.clear(); // initialize empty histogram with all zeros
    int half = img.rows / 2; // split into top and bottom halves
    cv::Mat top_half = img(cv::Rect(0, 0, img.cols, half));   // top half of the image
    cv::Mat bottom_half = img(cv::Rect(0, half, img.cols, img.rows - half));  // bottom half of the image

    std::vector<float> ftop, bottom;  // histograms for top and bottom halves
    extract_rgb_histogram(top_half, ftop, bins); // compute RGB histogram for top half
    extract_rgb_histogram(bottom_half, bottom, bins);  // compute RGB histogram for bottom half

    feat.insert(feat.end(), ftop.begin(), ftop.end()); // append top half histogram to feature vector
    feat.insert(feat.end(), bottom.begin(), bottom.end()); // append bottom half histogram to feature vector
}


// Task-4: Texture-color histogram (color histogram + texture histogram)
void extract_texture_color_feature(const cv::Mat &img, std::vector<float> &feat, int color_bins, int tex_bins) {
    feat.clear(); // initialize empty histogram with all zeros
    
    //Part A: Color histogram
    std::vector<float> color_fast;
    extract_rgb_histogram(img, color_fast, color_bins); // compute RGB histogram for the whole image

    // Part B: texture histogram using Sobel gradients magnitude
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY); // convert to grayscale for texture analysis

    cv::Mat sobelX, sobelY;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0, 3); // compute Sobel gradient in x direction
    cv::Sobel(gray, sobelY, CV_32F, 0, 1, 3); // compute Sobel gradient in y direction

    cv::Mat magnitude;
    cv::magnitude(sobelX, sobelY, magnitude); // compute gradient magnitude per pixel

    double max_mag;
    cv::minMaxLoc(sobelX, nullptr, &max_mag); // find maximum gradient magnitude for normalization
    if (max_mag < 1.0) {
        max_mag = 1.0; // avoid division by zero if image is very smooth
    }

    std::vector<float> texture_fast(tex_bins, 0.0f); // initialize texture histogram with all zeros
    for (int r=0; r < magnitude.rows; r++) {
        for (int c=0; c < magnitude.cols; c++) {
            float m = magnitude.at<float>(r,c); // gradient magnitude at this pixel
            int bin = std::min((int) (m / max_mag * tex_bins), tex_bins - 1); // bin index for this magnitude
            texture_fast[bin] += 1.0f; // increment count for this bin
        }
    }
    normalize_histogram(texture_fast); // convert counts to probabilities

    feat.insert(feat.end(), color_fast.begin(), color_fast.end()); // append color histogram to feature vector
    feat.insert(feat.end(), texture_fast.begin(), texture_fast.end()); // append texture histogram to feature vector
    // color_bins ^3 + tex_bins = 512 + 16 = 528 floats
}

// Task-7: HV Histogram, 3x3 spatial grid of HSV histograms (hue and saturation only, value ignored)
void extract_custom_feature(const cv::Mat &img, std::vector<float> &feat) {
    feat.clear(); // initialize empty histogram with all zeros
    
    //Convert BGR to HSV color space
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV); // convert to HSV color space for hue-saturation analysis

    // Part-A: whole-image HSV Histogram (hue and saturation only, value ignored)
    int h_bins = 12; // number of bins for hue
    int s_bins = 4; // number of bins for saturation   
    int v_bins = 4;  // number of bins for value
    std::vector<float> hsv_hist(h_bins * s_bins * v_bins, 0.0f); // initialize HSV histogram with all zeros
    for (int r=0; r < hsv.rows; r++) {
        for (int c=0; c < hsv.cols; c++) {
            cv::Vec3b px = hsv.at<cv::Vec3b>(r,c); // pixel value at (r,c) in HSV space
            int h_bin = std::min((int)(px[0] * h_bins /180), h_bins - 1); // bin index for hue channel
            int s_bin = std::min((int)(px[1] * s_bins /256), s_bins - 1); // bin index for saturation channel
            int v_bin = std::min((int)(px[2] * v_bins /256), v_bins - 1); // bin index for value channel
            hsv_hist[h_bin * s_bins * v_bins + s_bin * v_bins + v_bin] += 1.0f; // increment count for this (h_bin, s_bin, v_bin) bin
        }
    }
    normalize_histogram(hsv_hist); // convert counts to probabilities
    feat.insert(feat.end(), hsv_hist.begin(), hsv_hist.end()); // append HSV histogram to feature vector


    // Part-B: 3X3 spatial grid - 9 small RGB histograms capture where colors are
    int gr = 3; // grid rows
    int gc = 3; // grid columns
    int cell_h = img.rows / gr; // height of each grid cell
    int cell_w = img.cols / gc; // width of each grid cell
    for (int gr_i=0; gr_i < gr; gr_i++) {
        for (int gc_j=0; gc_j < gc; gc_j++){
            int y = gr_i * cell_h; // y-coordinate of the top-left corner of this grid cell
            int x = gc_j * cell_w; // x-coordinate of the top-left corner of this grid cell
            int h = (gr_i == gr-1) ? (img.rows - y) : cell_h; // height of this grid cell (adjust for last row)
            int w = (gc_j == gc-1) ? (img.cols - x) : cell_w; // width of this grid cell (adjust for last column)
            cv::Mat cell = img(cv::Rect(x, y, w, h)); // extract this grid cell from the image
            std::vector<float> cell_hist;
            extract_rgb_histogram(cell, cell_hist, 4); // compute RGB histogram for this grid cell with 4 bins per channel (64 floats per cell)
            feat.insert(feat.end(), cell_hist.begin(), cell_hist.end()); // append this cell's histogram to the feature vector
        }
    }
    // Total feature length = 192 (whole-image HSV) + 9*64 (3x3 grid of RGB histograms) = 192 + 576 = 768 floats
}


// Distance Metrics
float ssd_distance(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        std::cerr << "Error: Vectors must be of the same size for SSD distance." << std::endl;
        return std::numeric_limits<float>::max(); // return max float as error value
    }
    float ssd = 0.0f;
    for (size_t i=0; i < a.size(); i++) {
        float diff = a[i] - b[i];
        ssd += diff * diff; // sum of squared differences
    }
    return ssd;
}


float histogram_intersection_distance(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        std::cerr << "Error: Vectors must be of the same size for histogram intersection distance." << std::endl;
        return 1.0f; // return max distance as error value
    }
    float intersection = 0.0f;
    for (size_t i=0; i < a.size(); i++) {
        intersection += std::min(a[i], b[i]); // sum of minimum values in each bin
    }
    return 1.0f - intersection; // convert similarity to distance
}

float cosine_distance(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        std::cerr << "Error: Vectors must be of the same size for cosine distance." << std::endl;
        return 1.0f; // return max distance as error value
    }
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (size_t i=0; i < a.size(); i++) {
        dot_product += a[i] * b[i]; // sum of products of corresponding elements
        norm_a += a[i] * a[i]; // sum of squares for vector a
        norm_b += b[i] * b[i]; // sum of squares for vector b
    }
    norm_a = std::sqrt(norm_a); // magnitude of vector a
    norm_b = std::sqrt(norm_b); // magnitude of vector b
    if (norm_a < 1e-6 || norm_b < 1e-6) {
        return 1.0f; // if either vector is near zero, return max distance
    }
    float cosine_sim = dot_product / (norm_a * norm_b); // cosine similarity 
    cosine_sim = std::max(-1.0f, std::min(1.0f, cosine_sim)); // clamp to [-1, 1] to avoid numerical issues
    return 1.0f - cosine_sim; // convert similarity to distance
}

float combined_distance(const std::vector<float> &distances, const std::vector<float> &weights) {
    if (distances.size() != weights.size()) {
        std::cerr << "Error: Distances and weights must be of the same size for combined distance." << std::endl;
        return std::numeric_limits<float>::max(); // return max float as error value
    }
    float total_distance = 0.0f;
    for (size_t i=0; i < distances.size(); i++) {
        total_distance += distances[i] * weights[i]; // weighted sum of distances
    }
    return total_distance;
}


/*Extension-1 Advanced Features
    HOG-Lite: 2D gradient magnitude + orientation histogram
*/
void extract_hog_lite(const cv::Mat &img, std::vector<float> &feat, int mag_bins, int orient_bins) {
    feat.clear();
    feat.resize(mag_bins * orient_bins, 0.0f);

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    //Sobel x,y gradients
    cv::Mat sobelX, sobelY, mag, angle;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0, 3); // compute Sobel gradient in x direction
    cv::Sobel(gray, sobelY, CV_32F, 0, 1, 3); // compute Sobel gradient in y direction

    cv::cartToPolar(sobelX, sobelY, mag, angle, true);

    double max_mag;
    cv::minMaxLoc(mag, nullptr, &max_mag);
    if (max_mag < 1.0) {
        max_mag = 1.0;
    }

    for (int r = 0; r < mag.rows; r++) {
        for (int c = 0; c < mag.cols; c++) {
            float m = mag.at<float>(r, c);
            // Use unsigned orientation 0-180:
            // A left-right edge and a right-left edge look identical, so we fold 180-360 back onto 0-180 using fmod.
            float a = std::fmod(angle.at<float>(r, c), 180.0f);
            if (a < 0.0f) a += 180.0f;
 
            int mb = std::min((int)(m / max_mag * mag_bins),    mag_bins    - 1);
            int ob = std::min((int)(a / 180.0f  * orient_bins), orient_bins - 1);
            // Vote into the 2D (magnitude-bin, orientation-bin) cell
            feat[mb * orient_bins + ob] += 1.0f;
        }
    }
    normalize_histogram(feat);
    // Output: mag_bins × orient_bins = 72 normalised floats (default 8×9)
}



// Colour moments: mean, std, skewness per HSV channel
void extract_color_moments(const cv::Mat &img, std::vector<float> &feat) {
    feat.clear();
 
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
 
    // Split the 3-channel HSV Mat into three separate single-channel Mats
    std::vector<cv::Mat> channels(3);
    cv::split(hsv, channels);   // channels[0]=H, channels[1]=S, channels[2]=V
 
    for (int ch = 0; ch < 3; ch++) {
        // cv::meanStdDev computes mean and std dev over ALL pixels in one call.
        cv::Scalar mean_s, std_s;
        cv::meanStdDev(channels[ch], mean_s, std_s);
        double mean_v = mean_s[0];
        double std_v  = std_s[0];
 
        // Skewness = cube_root of E[(x - mean)^3].
        // The cube root preserves the sign so we can tell which tail is longer.
        double skew = 0.0;
        int N = channels[ch].rows * channels[ch].cols;
        for (int r = 0; r < channels[ch].rows; r++)
            for (int c = 0; c < channels[ch].cols; c++) {
                double d = (double)channels[ch].at<uchar>(r, c) - mean_v;
                skew += d * d * d;   // accumulate third moment
            }
        skew = std::cbrt(skew / N);  // normalise then cube-root
 
        // Normalise to approximately [0,1] so SSD treats all moments equally
        feat.push_back((float)(mean_v / 255.0));
        feat.push_back((float)(std_v  / 128.0));
        feat.push_back((float)(skew   / 128.0));
    }
    // Output: 3 channels × 3 statistics = 9 floats
}
 
// LBP helper: count 0↔1 transitions in the circular 8-bit pattern
static int lbp_transitions(uint8_t p) {
    int t = 0;
    for (int i = 0; i < 8; i++) {
        int a = (p >> i) & 1;
        int b = (p >> ((i + 1) % 8)) & 1;  // wraps 7->0 for the circular check
        if (a != b) t++;
    }
    return t;
}
 
// LBP texture: Local Binary Pattern histogram
void extract_lbp_texture(const cv::Mat &img, std::vector<float> &feat,
                         bool use_uniform) {
    feat.clear();
    // 59 bins: 58 uniform patterns + 1 catch-all for non-uniform patterns.
    // 256 bins: one bin per possible 8-bit code (full LBP).
    int n_bins = use_uniform ? 59 : 256;
    feat.resize(n_bins, 0.0f);
 
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
 
    // 8-neighbour offsets in clockwise order starting from top-left:
    // (-1,-1) (-1,0) (-1,+1) (0,+1) (+1,+1) (+1,0) (+1,-1) (0,-1)
    int dr[] = {-1, -1, -1,  0,  1,  1,  1,  0};
    int dc[] = {-1,  0,  1,  1,  1,  0, -1, -1};
 
    // Skip the 1-pixel border — those pixels don't have all 8 neighbours
    for (int r = 1; r < gray.rows - 1; r++) {
        for (int c = 1; c < gray.cols - 1; c++) {
            uint8_t centre  = gray.at<uchar>(r, c);
            uint8_t pattern = 0;
            // For each of the 8 neighbours: set bit k if neighbour >= centre
            for (int k = 0; k < 8; k++)
                if (gray.at<uchar>(r + dr[k], c + dc[k]) >= centre)
                    pattern |= (uint8_t)(1 << k);
 
            if (use_uniform) {
                if (lbp_transitions(pattern) <= 2) {
                    // Uniform pattern: bin by number of 1-bits (0 through 8) _builtin_popcount counts the number of set bits.
                    feat[__builtin_popcount(pattern)]++;
                } else {
                    feat[58]++;  // all non-uniform patterns -> last bin
                }
            } else {
                feat[pattern]++;  // full LBP: one bin per code 0-255
            }
        }
    }
    normalize_histogram(feat);
    // Output: 59 normalised floats (use_uniform=true, default)
}
 
// Combined advanced: colour_moments + hog_lite + lbp
void extract_combined_advanced(const cv::Mat &img, std::vector<float> &feat) {
    feat.clear();
 
    std::vector<float> moments, hog, lbp;
    extract_color_moments(img, moments);     //   9 floats
    extract_hog_lite(img, hog, 8, 9);       //  72 floats
    extract_lbp_texture(img, lbp, true);    //  59 floats
 
    feat.insert(feat.end(), moments.begin(), moments.end());
    feat.insert(feat.end(), hog.begin(),     hog.end());
    feat.insert(feat.end(), lbp.begin(),     lbp.end());
    // Output: 9 + 72 + 59 = 140 floats
}


// Benchmark Utility (Extension-1)
void run_feature_benchmark(const std::string &target_path, const std::string &image_dir, int N) {
    cv::Mat target = cv::imread(target_path);
    if (target.empty()) {
        std::cerr << "[benchmark] Cannot load: " << target_path << "\n";
        return;
    }
    std::string target_base = fs::path(target_path).filename().string();
 
    // All methods to benchmark — each with its feature type and metric string.
    // These are exactly the same feature/metric pairs used by cbir.cpp.
    struct Method {
        std::string label;
        std::string feat_type;
        std::string dist_type;
    };
    const std::vector<Method> methods = {
        {"Baseline 7x7 (SSD)",             "baseline",      "ssd"},
        {"RG chromaticity 16x16 (H.Int.)", "rg_hist",       "hist_intersect"},
        {"RGB histogram 8³ (H.Int.)",       "rgb_hist",      "hist_intersect"},
        {"Spatial top+bottom (combined)",   "spatial_hist",  "combined"},
        {"Texture + colour (combined)",     "texture_color", "combined"},
        {"Custom HSV+grid (H.Int.)",        "custom",        "hist_intersect"},
        {"HOG-lite 8x9 (H.Int.)",           "hog_lite",      "hist_intersect"},
        {"Colour moments 9-d (SSD)",        "color_moments", "ssd"},
        {"LBP uniform 59-d (H.Int.)",       "lbp",           "hist_intersect"},
        {"Combined advanced 140-d (SSD)",   "combined_adv",  "ssd"},
    };
 
    std::cout << "\n";

    std::cout << " EXTENSION 1 — FEATURE METHOD BENCHMARK "<< "\n";
    std::cout << " Target: " << std::left << std::setw(43) << target_base << "\n";
    std::cout << " op-N per method: " << std::setw(33) << N << "\n";
    std::cout << "\n\n";
 
    for (const auto &m : methods) {
        // Extract target's feature for this method
        std::vector<float> target_feat;
        extract_features(target, m.feat_type, target_feat);
        if (target_feat.empty()) {
            std::cout << m.label << " — SKIPPED (extraction failed)\n\n";
            continue;
        }
 
        // Score every database image
        struct BMatch { 
            std::string path; 
            float dist; 
        };
        std::vector<BMatch> results;
 
        for (const auto &entry : fs::directory_iterator(image_dir)) {
            std::string path = entry.path().string();
            if (!is_valid_image_file(path)){
                continue;
            } 
            if (fs::path(path).filename().string() == target_base) {
                continue;
            }
            cv::Mat db_img = cv::imread(path);
            if (db_img.empty()) {
                continue;
            }
            std::vector<float> db_feat;
            extract_features(db_img, m.feat_type, db_feat);
            if (db_feat.empty() || db_feat.size() != target_feat.size()) {
                continue;
            }
            float dist = compute_distance(target_feat, db_feat,
                                          m.dist_type, m.feat_type);
            results.push_back({path, dist});
        }
 
        std::sort(results.begin(), results.end(), [](const BMatch &a, const BMatch &b){ return a.dist < b.dist; });
 
        std::cout << m.label << "  [" << target_feat.size() << " dims]\n";
        int show = std::min(N, (int)results.size());
        for (int i = 0; i < show; i++) {
            std::cout << "  " << (i+1) << ". " 
            << fs::path(results[i].path).filename().string() << "  (dist=" << std::fixed << std::setprecision(4) 
            << results[i].dist << ")\n";
        }
        std::cout << "\n";
    }
}
