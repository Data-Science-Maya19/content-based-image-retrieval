/*  NAME: Mayura Zadane   DATE: 05/31/2026
    PURPOSE: This is the ONE AND ONLY feature header for the entire project. (ALL FEATURE EXTRACTION AND DISTANCE METRICS)
  It covers ALL tasks (1-7) and all Extension 1 advanced features*/
#ifndef FEATURES_H
#define FEATURES_H

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

/*** CORE FEATURES FUNCTIONS */

/* Check the file format. Used in all programs when iterating through data/ directory */
bool is_valid_image_file(const std::string &path);

/* Extract features from an image  - given the feature_type string, calls the extraction function and fills features.
Parameters: 
- feature_type - a string that specifies which feature extraction method to use (e.g., "baseline", "rg_hist", "rgb_hist", "spatial_hist", "texture_color")
- img - the input image (BGR, OpenCV Mat)
- feat - the output feature vector (filled by the function based on the specified feature_type)
*/
void extract_features(const cv::Mat &img, const std::string &feature_type, std::vector<float> &feat);


/*Unified dispatcher. Routes distance_metric string to the correct formula.
 
  For "combined": automatically splits a and b in half and computes
  histogram_intersection_distance on each half, then averages them.
  This works for both spatial_hist (top/bottom) and texture_color
  (colour histogram / texture histogram) because both concatenate two
  equal-length sub-vectors.
 
  feature_type is only needed to confirm the split behaviour for "combined".
*/
float compute_distance(const std::vector<float> &a,
                       const std::vector<float> &b,
                       const std::string &distance_metric,
                       const std::string &feature_type = "");




/****************************************************
  Below are the specific feature extraction functions for each task.
  You can call these directly from extract_features() based on the feature_type string.
****************************************************/

/* TASK-1: BASELINE - 7x7 center patch
    Extracts 7x7 pixel patch from center of the img, flattens to a 147-dim vector (7x7x3).
    PARAMETERS:
    - img: input BGR image
    - feat: output feature vector (147 floats)
*/
void extract_baseline_feature(const cv::Mat &img, std::vector<float> &feat);


/* TASK-2: RG_HIST - Red-Green Histogram
    Computer 2D histigram in "rg-chromaticity" color space, which normalizes out brightness.
    r = R / (R + G + B)
    g = G / (R + G + B)
    The histogram counts how many pixels fall into each (r, g) bin.
    PARAMETERS:
    - img: input BGR image
    - feat: output flattened histogram as vector of floats (normalized)
    - bins: number of bins per dimension (e.g., 16 gives 16x16=256 values)
*/
void extract_rg_histogram(const cv::Mat &img, std::vector<float> &feat, int bins=16);


/* TASK-2: RGB_3D Histogram
    Extracts 3D histogram of all three channels (R, G, B) from the image.
    PARAMETERS:
    - img: input BGR image
    - feat: output flattened 3D histogram as vector of floats (normalized)
    - bins: bins per channel (e.g., 8 gives 8x8x8=512 values)
*/
void extract_rgb_histogram(const cv::Mat &img, std::vector<float> &feat, int bins=16);


/* TASK-3: Spatial Histograms
    Spits he image into regions (e.g., 3x3 grid) and computes a histogram for each region, then concatenates them.
    Splits into top/bottom halves:
    - Top half histogram: captures sky, upper background
    - Bottom half histogram: captures ground, foreground
    PARAMETERS:
    - img: input BGR image
    - feat: output feature vector (concatenated histograms from all regions)
    - bins: number of bins for each histogram 
*/
void extract_spatial_histogram(const cv::Mat &img, std::vector<float> &feat, int bins=16);


/* TASK-4: Texture and Color Features
    Combines whole image color histogram with texture histigrams. Texture is captured using Sobel features -
    - Compute Sobel gradients in x and y directions to capture edge information (texture).
    - sobelX detects vertical edges (horizontal gradients)
    - sobelY detects horizontal edges (vertical gradients)
    - magnitude = sqrt(sobelX^2 + sobelY^2) - how strong the edge is
    PARAMETERS:
    - img: input BGR image
    - feat: output feature vector (concatenated color histogram + texture histogram)
    - color_bins: number of bins for the color histogram
    - tex_bins: number of bins for the texture/magnitude histogram
*/
void extract_texture_color_feature(const cv::Mat &img, std::vector<float> &feat, int color_bins=8, int tex_bins=16);


/* TASK-7: Custom Features
    Your own feature design. This example combines:
    - HSV histogram (hue is color, saturation is richness, value is brightness)
    - Spatial grid histograms (divides image into a 3x3 grid)
    PARAMETERS:
    - img: input BGR image
    - feat: output feature vector
*/
void extract_custom_feature(const cv::Mat &img, std::vector<float> &feat);



// TASK-5: Distance Matrix
/* Sum of Squared Differences (SSD)
    Measures how different two vectors are. Result is 0 if the vectors are identical, larger if they differ more.
    Formula: sum of (a[i] - b[i])^2 for all i
    a, b - two feature vectors (must be the same length)
    Returns: the SSD distance (smaller = more similar)
*/
float ssd_distance(const std::vector<float> &a, const std::vector<float> &b);


/* Histogram Intersection Distance
    Measures dissimilarity between two normalized histograms.
    Histogram intersection similarity: sum of min(a[i], b[i])
    Since histograms are normalized (sum to 1.0), this gives a value in [0, 1]. Higher = more similar.
    We convert to a DISTANCE by returning: 1.0 - intersection
    So: 0 = identical histograms, 1 = completely different.
    a, b - two normalized histogram vectors
    Returns: distance in [0, 1] (smaller = more similar)
*/
float histogram_intersection_distance(const std::vector<float> &a, const std::vector<float> &b);


/* Cosine Distance
    Measures the cosine of the angle between two vectors in a multi-dimensional space.
    Formula: 1 - (a . b) / (||a|| * ||b||)
    Returns a value in [0, 2], where 0 means identical direction (most similar), and 2 means opposite direction (most different).
    a, b - two feature vectors
    Returns: cosine distance (smaller = more similar)
*/
float cosine_distance(const std::vector<float> &a, const std::vector<float> &b);


/* Combined Distance
    Weighted combination of multiple distance metrics. You can adjust the weights to emphasize certain aspects of similarity.
    distances - a vector of individual distance values (e.g., [ssd_distance, histogram_intersection_distance, cosine_distance])
    weights - a vector of weights corresponding to each distance metric (must be the same length as distances)
    Returns: combined distance (smaller = more similar)
*/
float combined_distance(const std::vector<float> &distances, const std::vector<float> &weights);


/* Extension-1 Advanced Feature Extension
    Histogram of oriented gradients
    Builds a 2D histogram of (gradient magnitude, gradient orientation):
    Axis 1 — magnitude  (how strong is the edge at this pixel?)
    Axis 2 — orientation  (which direction does the edge point, 0-180)
 
  This is more discriminative than Task 4's magnitude-only histogram
  because it also tells us WHICH DIRECTION edges point — a fence has
  mostly vertical edges; a beach horizon has mostly horizontal ones.
 
  Uses cv::cartToPolar(Gx, Gy) to get both magnitude and angle in one call.
 
  mag_bins    - bins for strength   (default 8)
  orient_bins - bins for direction  (default 9 → 20 per bin)
  Output:  mag_bins × orient_bins = 72 normalised floats.
  Distance metric to use: "hist_intersect" */
void extract_hog_lite(const cv::Mat &img, std::vector<float> &feat, int mag_bins = 8, int orient_bins = 9);


/* Computes three statistical moments of each HSV channel:
    Mean     — average value (where is the centre of the distribution?)
    Std dev  — spread (how varied is the colour across the image?)
    Skewness — asymmetry; cube root of E[(x-mean)³], preserves sign.
 
  Despite having only 9 values, colour moments are surprisingly effective
  and are used in professional CBIR systems (e.g. MPEG-7 standard).
 
  Output:  9 normalised floats [H_mean, H_std, H_skew, S_..., V_...].
  Distance metric to use: "ssd"
*/
void extract_color_moments(const cv::Mat &img, std::vector<float> &feat);


/*Local Binary Pattern texture descriptor.
 
  For each non-border pixel:
    1. Compare it to each of its 8 neighbours (clockwise from top-left).
    2. Set bit k = 1 if neighbour[k] >= centre pixel, else 0.
    3. The resulting 8-bit integer (0-255) is the LBP code for this pixel.
    4. Accumulate a histogram of LBP codes across the whole image.
 
  Uniform LBP (use_uniform=true):
    A pattern is "uniform" if it has at most 2 binary transitions
    (0->1 or 1->0) in the 8-bit circular sequence.  These 58 patterns
    correspond to visually meaningful structures — edges, corners, flat
    regions.  All 198 non-uniform patterns are merged into one bin.
    Result: 58 + 1 = 59 bins.
 
  LBP is rotation-invariant: rotating the image shifts the neighbour
  order, but the count of brighter/darker neighbours stays the same.
 
  use_uniform - true → 59 bins (recommended), false = 256 bins
  Output:  59 normalised floats (use_uniform=true).
  Distance metric to use: "hist_intersect"
*/
void extract_lbp_texture(const cv::Mat &img, std::vector<float> &feat, bool use_uniform = true);


/*Concatenates the three Extension 1 descriptors into one feature vector:
    color_moments  =  9 floats (colour statistics)
    hog_lite =  72 floats (directional texture)
    lbp_texture =59 floats (local texture patterns)
 
  Total: 140 floats. The richest single-vector classic feature in this
  project.  Captures colour, global texture direction, and local texture
  microstructure simultaneously.
  Distance metric to use: "ssd"
*/
void extract_combined_advanced(const cv::Mat &img, std::vector<float> &feat);


/* Runs every classic feature method on the same target image and prints
  the top-N results for each method side-by-side.  Useful for your report
  comparison section — run once and get a table across all methods.
 
  Triggered in cbir.cpp when feature_type argument == "benchmark".
 
  target_path - full path to the query image
  image_dir - directory containing the database images
  N - number of top results to print per method (default 5)
*/
void run_feature_benchmark(const std::string &target_path, const std::string &image_dir, int N = 5);

#endif