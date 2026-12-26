/*-------------------------------------------------------------------------------
 This file is part of ranger.

 Copyright (c) [2014-2018] [Marvin N. Wright]

 This software may be modified and distributed under the terms of the MIT license.

 Please note that the C++ core of ranger is distributed under MIT license and the
 R package "ranger" under GPL3 license.
 #-------------------------------------------------------------------------------*/

#include <algorithm>
#include <iostream>
#include <iterator>
#include <utility>

#include <ctime>

#include "utility.h"
#include "TreeRegression.h"
#include "Data.h"

namespace ranger {

TreeRegression::TreeRegression(std::vector<std::vector<size_t>>& child_nodeIDs, std::vector<size_t>& split_varIDs,
    std::vector<double>& split_values) :
    Tree(child_nodeIDs, split_varIDs, split_values), counter(0), sums(0) {
}

void TreeRegression::allocateMemory() {
  // Init counters if not in memory efficient mode
  if (!memory_saving_splitting) {
    size_t max_num_splits = data->getMaxNumUniqueValues();

    // Use number of random splits for extratrees
    if (splitrule == EXTRATREES && num_random_splits > max_num_splits) {
      max_num_splits = num_random_splits;
    }

    counter.resize(max_num_splits);
    sums.resize(max_num_splits);
  }
}

double TreeRegression::estimate(size_t nodeID) {

  // Mean of responses of samples in node
  double sum_responses_in_node = sumNodeResponse(nodeID);

  size_t num_samples_in_node = splitrule == HIERARCHICAL_PROJECTED ?
      projected_node_samples[nodeID].size() : end_pos[nodeID] - start_pos[nodeID];
  if (splitrule == POISSON && sum_responses_in_node == 0.) {
    // Poisson is not allowed to predict 0.
    // We use a weighted average of parent and child mean values,
    // see vignette "Introduction to Rpart" Chapter 8.2 and
    // https://ssrn.com/abstract=2870308 Chapter 6.1.3
    
    // Search for parent's nodeID: loop over all nodeIDs
    size_t parent_nodeID = 0;
    bool found = false;
    // Loop over left child nodes
    for(std::size_t i = 0; i < child_nodeIDs[0].size(); ++i) {
      // Break if parent node found
      if (child_nodeIDs[0][i] == nodeID) {
        parent_nodeID = i;
        found = true;
        break;
      }
    }
    if (!found) {
      // Loop over right child nodes
      for(std::size_t i = 0; i < child_nodeIDs[1].size(); ++i) {
        // Break if parent node found
        if (child_nodeIDs[1][i] == nodeID) {
          parent_nodeID = i;
          found = true;
          break;
        }
      }
    }
    
    double sum_responses_in_parent = sumNodeResponse(parent_nodeID);
    size_t num_samples_in_parent = end_pos[parent_nodeID] - start_pos[parent_nodeID];
    double mean_node = (sum_responses_in_node / (double) num_samples_in_node);
    double mean_parent = (sum_responses_in_parent / (double) num_samples_in_parent);
    double alpha = num_samples_in_node * mean_parent/(num_samples_in_node * mean_parent + poisson_tau);
    return alpha * mean_node + (1 - alpha) * mean_parent;
  } else {
    return (sum_responses_in_node / (double) num_samples_in_node);
  }
}

void TreeRegression::appendToFileInternal(std::ofstream& file) { // #nocov start
  // Empty on purpose
} // #nocov end

bool TreeRegression::splitNodeInternal(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {

  const size_t num_samples_node = splitrule == HIERARCHICAL_PROJECTED ?
      projected_node_samples[nodeID].size() : end_pos[nodeID] - start_pos[nodeID];
  
  // Save node statistics
  if (save_node_stats) {
    num_samples_nodes[nodeID] = num_samples_node;
    node_predictions[nodeID] = estimate(nodeID);
  }

    /* HIERARCHICAL MODE */
    /* This never becomes true. It is left in case the other code is modified.
    Also, it is called for its side effects (setting up possible_split_varIDs and hierarchical_activation_split) */
  if (prepareHierarchicalSplit(nodeID, possible_split_varIDs)) {
    return false;
  }

  // Stop if maximum node size or depth reached and if we are not in hierarchical mode
  if (!hierarchical_activation_split && (num_samples_node <= (*min_node_size)[0] || (nodeID >= last_left_nodeID && max_depth > 0 && depth >= max_depth))) {
    split_values[nodeID] = estimate(nodeID);
    return true;
  }

  // Check if node is pure and set split_value to estimate and stop if pure
  bool pure = true;
  double pure_value = 0;
  const size_t sample_count = splitrule == HIERARCHICAL_PROJECTED ?
      projected_node_samples[nodeID].size() : end_pos[nodeID] - start_pos[nodeID];
  for (size_t i = 0; i < sample_count; ++i) {
    size_t sampleID = splitrule == HIERARCHICAL_PROJECTED ?
        projected_node_samples[nodeID][i] : sampleIDs[start_pos[nodeID] + i];
    double value = data->get_y(sampleID, 0);
    if (i != 0 && value != pure_value) {
      pure = false;
      break;
    }
    pure_value = value;
  }
  /* Now it does not stop if we are in hierarchical mode since we want to always split wrt the activation variable */
  if (pure && !hierarchical_activation_split) {
    if (splitrule == POISSON && pure_value == 0.) {
      split_values[nodeID] = estimate(nodeID);
    } else {
      split_values[nodeID] = pure_value;
    }
    return true;
  }

  auto planned_split = planned_splits.find(nodeID);
  if (planned_split != planned_splits.end()) {
    const PlannedSplit split = planned_split->second;
    split_varIDs[nodeID] = split.varID;
    split_values[nodeID] = split.value;
    nan_go_right = split.nan_go_right;
    if (save_node_stats) {
      split_stats[nodeID] = split.score;
    }
    if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
      addImpurityImportance(nodeID, split.varID, split.score);
    }
    saveSplitVarID(split.varID);
    planned_splits.erase(planned_split);
    return false;
  }

  // Find best split, stop if no decrease of impurity
  bool stop;
  if (splitrule == MAXSTAT && !hierarchical_activation_split) {
    stop = findBestSplitMaxstat(nodeID, possible_split_varIDs);
  } else if (splitrule == EXTRATREES && !hierarchical_activation_split) {
    stop = findBestSplitExtraTrees(nodeID, possible_split_varIDs);
  } else if (splitrule == BETA && !hierarchical_activation_split) {
    stop = findBestSplitBeta(nodeID, possible_split_varIDs);
  } else if (splitrule == POISSON && !hierarchical_activation_split) {
    stop = findBestSplitPoisson(nodeID, possible_split_varIDs);
  } else if (splitrule == HIERARCHICAL_PROJECTED) {
    stop = !findBestProjectedSplit(nodeID, possible_split_varIDs);
  } else { /* For hierarchical mode we use the default split finding method */
    stop = findBestSplit(nodeID, possible_split_varIDs);
  }

  if (stop) {
    /* True if we have more than one activation level. Calling this function for its side effects */
    if (hierarchical_activation_split) {
      return false;
    }
    split_values[nodeID] = estimate(nodeID);
    return true;
  }

  return false;
}

void TreeRegression::createEmptyNodeInternal() {
  lookahead_allowed.push_back(lookahead_allowed.empty());
  if (save_node_stats) {
    node_predictions.push_back(0);
  }
}

double TreeRegression::computePredictionAccuracyInternal(std::vector<double>* prediction_error_casewise) {

  size_t num_predictions = prediction_terminal_nodeIDs.size();
  double sum_of_squares = 0;
  for (size_t i = 0; i < num_predictions; ++i) {
    double predicted_value = getPrediction(i);
    double real_value = data->get_y(oob_sampleIDs[i], 0);
    if (predicted_value != real_value) {
      double diff = (predicted_value - real_value) * (predicted_value - real_value);
      if (prediction_error_casewise) {
        (*prediction_error_casewise)[i] = diff;
      }
      sum_of_squares += diff;
    }
  }
  return (1.0 - sum_of_squares / (double) num_predictions);
}

bool TreeRegression::hasMultipleActivationLevels(const std::vector<size_t>& samples) const {
  if (activation_variable_id == std::numeric_limits<size_t>::max()) {
    return false;
  }

  double first_value = std::numeric_limits<double>::quiet_NaN();
  for (size_t sampleID : samples) {
    double value = data->get_x(sampleID, activation_variable_id);
    if (std::isnan(first_value)) {
      first_value = value;
    } else if (value != first_value) {
      return true;
    }
  }
  return false;
}

void TreeRegression::enumerateSplits(const std::vector<size_t>& samples, size_t varID, size_t min_bucket,
    const std::function<void(const SplitCandidate&)>& evaluate) {
  std::vector<double> values;
  values.reserve(samples.size());
  bool has_na = false;
  for (size_t sampleID : samples) {
    double value = data->get_x(sampleID, varID);
    if (std::isnan(value)) {
      has_na = true;
    } else {
      values.push_back(value);
    }
  }
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());

  if (data->isOrderedVariable(varID)) {
    if (values.size() < 2) {
      return;
    }

    for (size_t i = 0; i + 1 < values.size(); ++i) {
      double split_value = (values[i] + values[i + 1]) / 2;
      if (split_value == values[i + 1]) {
        split_value = values[i];
      }
      const size_t num_na_directions = has_na ? 2 : 1;
      for (size_t na_direction = 0; na_direction < num_na_directions; ++na_direction) {
        SplitCandidate candidate;
        candidate.varID = varID;
        candidate.value = split_value;
        candidate.nan_go_right = has_na && na_direction == 1;
        candidate.left_samples.reserve(samples.size());
        candidate.right_samples.reserve(samples.size());
        double sum_left = 0;
        double sum_right = 0;
        for (size_t sampleID : samples) {
          double value = data->get_x(sampleID, varID);
          double response = data->get_y(sampleID, 0);
          bool goes_right = std::isnan(value) ? candidate.nan_go_right : value > split_value;
          if (goes_right) {
            candidate.right_samples.push_back(sampleID);
            sum_right += response;
          } else {
            candidate.left_samples.push_back(sampleID);
            sum_left += response;
          }
        }
        const size_t n_left = candidate.left_samples.size();
        const size_t n_right = candidate.right_samples.size();
        if (n_left < min_bucket || n_right < min_bucket) {
          continue;
        }
        candidate.score = sum_left * sum_left / static_cast<double>(n_left) +
            sum_right * sum_right / static_cast<double>(n_right);
        const double sum_node = sum_left + sum_right;
        candidate.decrease = candidate.score -
            sum_node * sum_node / static_cast<double>(samples.size());
        candidate.valid = true;
        evaluate(candidate);
      }
    }
    return;
  }

  if (has_na || values.size() < 2 || values.size() >= sizeof(size_t) * 8) {
    return;
  }

  const size_t num_splits = (1ULL << values.size());
  for (size_t local_splitID = 1; local_splitID < num_splits / 2; ++local_splitID) {
    size_t splitID = 0;
    for (size_t j = 0; j < values.size(); ++j) {
      if (local_splitID & (1ULL << j)) {
        size_t factorID = static_cast<size_t>(std::floor(values[j])) - 1;
        splitID |= (1ULL << factorID);
      }
    }

    SplitCandidate candidate;
    candidate.varID = varID;
    candidate.value = static_cast<double>(splitID);
    candidate.left_samples.reserve(samples.size());
    candidate.right_samples.reserve(samples.size());
    double sum_left = 0;
    double sum_right = 0;
    for (size_t sampleID : samples) {
      double value = data->get_x(sampleID, varID);
      size_t factorID = static_cast<size_t>(std::floor(value)) - 1;
      double response = data->get_y(sampleID, 0);
      if (splitID & (1ULL << factorID)) {
        candidate.right_samples.push_back(sampleID);
        sum_right += response;
      } else {
        candidate.left_samples.push_back(sampleID);
        sum_left += response;
      }
    }
    const size_t n_left = candidate.left_samples.size();
    const size_t n_right = candidate.right_samples.size();
    if (n_left < min_bucket || n_right < min_bucket) {
      continue;
    }
    candidate.score = sum_left * sum_left / static_cast<double>(n_left) +
        sum_right * sum_right / static_cast<double>(n_right);
    const double sum_node = sum_left + sum_right;
    candidate.decrease = candidate.score -
        sum_node * sum_node / static_cast<double>(samples.size());
    candidate.valid = true;
    evaluate(candidate);
  }
}

bool TreeRegression::findBestSplitForSamples(const std::vector<size_t>& samples,
    const std::vector<size_t>& possible_split_varIDs, size_t min_bucket, SplitCandidate& best) {
  best.valid = false;
  best.score = -1;
  for (size_t varID : possible_split_varIDs) {
    if (data->isOrderedVariable(varID)) {
      std::vector<std::pair<double, double>> observations;
      observations.reserve(samples.size());
      double sum_na = 0;
      double sum_observed = 0;
      size_t num_na = 0;
      for (size_t sampleID : samples) {
        double value = data->get_x(sampleID, varID);
        if (std::isnan(value)) {
          sum_na += data->get_y(sampleID, 0);
          ++num_na;
        } else {
          double response = data->get_y(sampleID, 0);
          observations.emplace_back(value, response);
          sum_observed += response;
        }
      }
      if (observations.size() < 2) {
        continue;
      }
      std::sort(observations.begin(), observations.end(),
          [](const std::pair<double, double>& left, const std::pair<double, double>& right) {
        return left.first < right.first;
      });

      size_t n_left_observed = 0;
      double sum_left_observed = 0;
      size_t i = 0;
      while (i + 1 < observations.size()) {
        const double left_value = observations[i].first;
        while (i < observations.size() && observations[i].first == left_value) {
          ++n_left_observed;
          sum_left_observed += observations[i].second;
          ++i;
        }
        if (i == observations.size()) {
          break;
        }

        double split_value = (left_value + observations[i].first) / 2;
        if (split_value == observations[i].first) {
          split_value = left_value;
        }
        const size_t num_na_directions = num_na > 0 ? 2 : 1;
        for (size_t na_direction = 0; na_direction < num_na_directions; ++na_direction) {
          const bool nan_go_right = num_na > 0 && na_direction == 1;
          const size_t n_left = n_left_observed + (nan_go_right ? 0 : num_na);
          const size_t n_right = samples.size() - n_left;
          if (n_left < min_bucket || n_right < min_bucket) {
            continue;
          }
          const double sum_left = sum_left_observed + (nan_go_right ? 0 : sum_na);
          const double sum_node = sum_observed + sum_na;
          const double sum_right = sum_node - sum_left;
          const double score = sum_left * sum_left / static_cast<double>(n_left) +
              sum_right * sum_right / static_cast<double>(n_right);
          if (score > best.score) {
            best.valid = true;
            best.varID = varID;
            best.value = split_value;
            best.score = score;
            best.decrease = score - sum_node * sum_node / static_cast<double>(samples.size());
            best.nan_go_right = nan_go_right;
          }
        }
      }
    } else {
      enumerateSplits(samples, varID, min_bucket, [&best](const SplitCandidate& candidate) {
        if (candidate.valid && candidate.score > best.score) {
          best.valid = true;
          best.varID = candidate.varID;
          best.value = candidate.value;
          best.score = candidate.score;
          best.decrease = candidate.decrease;
          best.nan_go_right = candidate.nan_go_right;
        }
      });
    }
  }
  return best.valid;
}

void TreeRegression::enumerateProjectedSplits(const std::vector<size_t>& samples, size_t varID,
    size_t min_bucket, const std::function<void(const SplitCandidate&)>& evaluate) {
  std::vector<double> values;
  size_t active_missing = 0;
  for (size_t sampleID : samples) {
    if (!isVariableActiveForSample(sampleID, varID)) {
      continue;
    }
    const double value = data->get_x(sampleID, varID);
    if (std::isnan(value)) {
      ++active_missing;
    } else {
      values.push_back(value);
    }
  }
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  if (values.size() < 2) {
    return;
  }

  auto evaluate_split = [&](double split_value, size_t split_id, bool nan_go_right) {
    SplitCandidate candidate;
    candidate.varID = varID;
    candidate.value = data->isOrderedVariable(varID) ? split_value :
        static_cast<double>(split_id);
    candidate.nan_go_right = nan_go_right;
    candidate.left_samples.reserve(samples.size());
    candidate.right_samples.reserve(samples.size());
    double sum_left = 0;
    double sum_right = 0;
    for (size_t sampleID : samples) {
      if (!isVariableActiveForSample(sampleID, varID)) {
        continue;
      }
      const double value = data->get_x(sampleID, varID);
      const bool goes_right = std::isnan(value) ? nan_go_right :
          (data->isOrderedVariable(varID) ? value > split_value :
              (split_id & (1ULL << (static_cast<size_t>(std::floor(value)) - 1))) != 0);
      if (goes_right) {
        candidate.right_samples.push_back(sampleID);
        sum_right += data->get_y(sampleID, 0);
      } else {
        candidate.left_samples.push_back(sampleID);
        sum_left += data->get_y(sampleID, 0);
      }
    }
    const size_t n_left = candidate.left_samples.size();
    const size_t n_right = candidate.right_samples.size();
    if (n_left < min_bucket || n_right < min_bucket) {
      return;
    }
    const double score = sum_left * sum_left / static_cast<double>(n_left) +
        sum_right * sum_right / static_cast<double>(n_right);
    candidate.score = score;
    candidate.decrease = score - (sum_left + sum_right) * (sum_left + sum_right) /
        static_cast<double>(n_left + n_right);
    candidate.valid = true;
    evaluate(candidate);
  };

  const size_t num_na_directions = active_missing > 0 ? 2 : 1;
  if (data->isOrderedVariable(varID)) {
    for (size_t i = 0; i + 1 < values.size(); ++i) {
      double split_value = (values[i] + values[i + 1]) / 2;
      if (split_value == values[i + 1]) {
        split_value = values[i];
      }
      for (size_t na_direction = 0; na_direction < num_na_directions; ++na_direction) {
        evaluate_split(split_value, 0, active_missing > 0 && na_direction == 1);
      }
    }
    return;
  }

  if (values.size() >= sizeof(size_t) * 8) {
    return;
  }
  const size_t num_local_splits = 1ULL << values.size();
  for (size_t local_split_id = 1; local_split_id < num_local_splits / 2; ++local_split_id) {
    size_t split_id = 0;
    for (size_t i = 0; i < values.size(); ++i) {
      if (local_split_id & (1ULL << i)) {
        const size_t factor_id = static_cast<size_t>(std::floor(values[i])) - 1;
        split_id |= 1ULL << factor_id;
      }
    }
    for (size_t na_direction = 0; na_direction < num_na_directions; ++na_direction) {
      evaluate_split(0, split_id, active_missing > 0 && na_direction == 1);
    }
  }
}

bool TreeRegression::findBestProjectedSplit(size_t nodeID,
    const std::vector<size_t>& possible_split_varIDs) {
  const std::vector<size_t>& samples = projected_node_samples[nodeID];
  SplitCandidate best;
  best.decrease = -1;
  for (size_t varID : possible_split_varIDs) {
    enumerateProjectedSplits(samples, varID, (*min_bucket)[0],
        [&best](const SplitCandidate& candidate) {
      if (candidate.valid && candidate.decrease > 0 &&
          candidate.decrease > best.decrease) {
        best = candidate;
      }
    });
  }
  if (!best.valid) {
    return false;
  }

  split_varIDs[nodeID] = best.varID;
  split_values[nodeID] = best.value;
  nan_go_right = best.nan_go_right;
  if (save_node_stats) {
    split_stats[nodeID] = best.decrease;
  }
  if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
    addImpurityImportance(nodeID, best.varID, best.decrease);
  }
  saveSplitVarID(best.varID);
  return true;
}

bool TreeRegression::findBestSplitLookahead(size_t nodeID,
    const std::vector<size_t>& possible_split_varIDs, size_t& best_varID, double& best_value,
    double& best_decrease) {
  std::vector<size_t> node_samples;
  node_samples.reserve(end_pos[nodeID] - start_pos[nodeID]);
  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    node_samples.push_back(sampleIDs[pos]);
  }

  const std::mt19937_64 initial_random_state = random_number_generator;
  const bool initial_hierarchical_activation_split = hierarchical_activation_split;
  std::vector<uint>* initial_min_node_size = min_node_size;
  std::vector<uint>* initial_min_bucket = min_bucket;
  const uint initial_max_depth = max_depth;
  const size_t root_min_bucket = (*min_bucket)[0];
  double best_tree_score = -1;
  bool found = false;
  PlannedSplit best_left_split = {0, 0, 0, false};
  PlannedSplit best_right_split = {0, 0, 0, false};
  bool best_root_nan_go_right = false;

  // Reuse the same child mtry draws across candidates and leave the RNG ready
  // for the selected children to draw those candidate sets when they grow.
  for (size_t root_varID : possible_split_varIDs) {
    enumerateSplits(node_samples, root_varID, root_min_bucket,
        [&](const SplitCandidate& root_candidate) {
      if (!root_candidate.valid) {
        return;
      }

      random_number_generator = initial_random_state;
      SplitCandidate left_best;
      SplitCandidate right_best;
      bool left_valid = false;
      bool right_valid = false;

      std::vector<size_t> left_variables;
      prepareHierarchicalSplit(root_candidate.left_samples, left_variables);
      const size_t left_min_node_size = (*min_node_size)[0];
      const size_t left_min_bucket = (*min_bucket)[0];
      const bool left_depth_allows_split = max_depth == 0 || depth + 1 < max_depth;
      if (root_candidate.left_samples.size() > left_min_node_size && left_depth_allows_split) {
        left_valid = findBestSplitForSamples(root_candidate.left_samples, left_variables,
            left_min_bucket, left_best) && left_best.decrease > 0;
      }

      std::vector<size_t> right_variables;
      prepareHierarchicalSplit(root_candidate.right_samples, right_variables);
      const size_t right_min_node_size = (*min_node_size)[0];
      const size_t right_min_bucket = (*min_bucket)[0];
      const bool right_depth_allows_split = max_depth == 0 || depth + 1 < max_depth;
      if (root_candidate.right_samples.size() > right_min_node_size && right_depth_allows_split) {
        right_valid = findBestSplitForSamples(root_candidate.right_samples, right_variables,
            right_min_bucket, right_best) && right_best.decrease > 0;
      }

      hierarchical_activation_split = initial_hierarchical_activation_split;
      min_node_size = initial_min_node_size;
      min_bucket = initial_min_bucket;
      max_depth = initial_max_depth;
      random_number_generator = initial_random_state;

      if (!left_valid || !right_valid) {
        return;
      }

      const double tree_score = left_best.score + right_best.score;
      if (!found || tree_score > best_tree_score) {
        found = true;
        best_tree_score = tree_score;
        best_varID = root_candidate.varID;
        best_value = root_candidate.value;
        best_decrease = root_candidate.score;
        best_root_nan_go_right = root_candidate.nan_go_right;
        best_left_split = {left_best.varID, left_best.value, left_best.score,
            left_best.nan_go_right};
        best_right_split = {right_best.varID, right_best.value, right_best.score,
            right_best.nan_go_right};
      }
    });
  }

  hierarchical_activation_split = initial_hierarchical_activation_split;
  min_node_size = initial_min_node_size;
  min_bucket = initial_min_bucket;
  max_depth = initial_max_depth;
  random_number_generator = initial_random_state;

  if (!found) {
    lookahead_children_pending = false;
    return false;
  }

  nan_go_right = best_root_nan_go_right;
  pending_left_split = best_left_split;
  pending_right_split = best_right_split;
  lookahead_children_pending = true;
  return true;
}

void TreeRegression::setLookaheadChildSplits(size_t parent_nodeID, size_t left_nodeID,
    size_t right_nodeID) {
  if (lookahead_children_pending) {
    planned_splits[left_nodeID] = pending_left_split;
    planned_splits[right_nodeID] = pending_right_split;
    lookahead_allowed[left_nodeID] = false;
    lookahead_allowed[right_nodeID] = false;
    lookahead_children_pending = false;
  } else {
    const bool child_lookahead_allowed = lookahead_allowed[parent_nodeID];
    lookahead_allowed[left_nodeID] = child_lookahead_allowed;
    lookahead_allowed[right_nodeID] = child_lookahead_allowed;
  }
}

void TreeRegression::setProjectedChildSamples(size_t parent_nodeID, size_t left_nodeID,
    size_t right_nodeID) {
  std::vector<size_t>& left_samples = projected_node_samples[left_nodeID];
  std::vector<size_t>& right_samples = projected_node_samples[right_nodeID];
  const size_t split_varID = split_varIDs[parent_nodeID];
  const double split_value = split_values[parent_nodeID];
  if (child_nodeIDs.size() > 2) {
    child_nodeIDs[2][parent_nodeID] = nan_go_right ? right_nodeID : left_nodeID;
  }
  for (size_t sampleID : projected_node_samples[parent_nodeID]) {
    if (!isVariableActiveForSample(sampleID, split_varID)) {
      left_samples.push_back(sampleID);
      right_samples.push_back(sampleID);
      continue;
    }
    const double value = data->get_x(sampleID, split_varID);
    bool goes_right = nan_go_right;
    if (!std::isnan(value)) {
      if (data->isOrderedVariable(split_varID)) {
        goes_right = value > split_value;
      } else {
        const size_t factor_id = static_cast<size_t>(std::floor(value)) - 1;
        const size_t split_id = static_cast<size_t>(std::floor(split_value));
        goes_right = (split_id & (1ULL << factor_id)) != 0;
      }
    }
    (goes_right ? right_samples : left_samples).push_back(sampleID);
  }
}

bool TreeRegression::findBestSplit(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {

  size_t num_samples_node = end_pos[nodeID] - start_pos[nodeID];
  double best_decrease = -1;
  size_t best_varID = 0;
  double best_value = 0;

  // Compute sum of responses in node
  double sum_node = sumNodeResponse(nodeID);

  // Stop early if no split posssible
  bool lookahead_split = false;
  if (splitrule == HIERARCHICAL_LOOKAHEAD && lookahead_allowed[nodeID] &&
      num_samples_node >= 2 * (*min_bucket)[0]) {
    std::vector<size_t> node_samples;
    node_samples.reserve(num_samples_node);
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      node_samples.push_back(sampleIDs[pos]);
    }
    if (hasMultipleActivationLevels(node_samples)) {
      lookahead_split = findBestSplitLookahead(nodeID, possible_split_varIDs,
          best_varID, best_value, best_decrease);
    }
  }

  if (!lookahead_split && num_samples_node >= 2 * (*min_bucket)[0]) {
    // For all possible split variables
    for (auto& varID : possible_split_varIDs) {

      // Find best split value, if ordered consider all values as split values, else all 2-partitions
      if (data->isOrderedVariable(varID)) {

        // Use memory saving method if option set
        if (memory_saving_splitting) {
          findBestSplitValueSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease);
        } else {
          // Use faster method for both cases
          double q = (double) num_samples_node / (double) data->getNumUniqueDataValues(varID);
          if (q < Q_THRESHOLD) {
            if (data->hasNA()) {
              findBestSplitValueNanSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease);
            } else {
              findBestSplitValueSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease);
            }
          } else {
            if (data->hasNA()) {
              findBestSplitValueNanLargeQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease); 
            } else {
              findBestSplitValueLargeQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease); 
            }
          }
        }
      } else {
        findBestSplitValueUnordered(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease);
      }
    }
  }

  // Stop if no good split found
  if (best_decrease < 0) {
    return true;
  }

  // Save best values
  split_varIDs[nodeID] = best_varID;
  split_values[nodeID] = best_value;
  
  // Save split statistics
  if (save_node_stats) {
    split_stats[nodeID] = best_decrease;
  }

  // Compute decrease of impurity for this node and add to variable importance if needed
  if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
    addImpurityImportance(nodeID, best_varID, best_decrease);
  }

  // Regularization
  saveSplitVarID(best_varID);

  return false;
}

std::vector<std::vector<size_t>> TreeRegression::getProjectedFrontiers(size_t sampleID,
    const Data* prediction_data, std::vector<size_t>* inactive_split_varIDs,
    std::vector<size_t>* first_projected_parent, size_t* first_projected_parent_depth) const {
  const double activation_value = prediction_data->get_x(sampleID, activation_variable_id);
  if (std::isnan(activation_value) || activation_value < 1 ||
      std::floor(activation_value) != activation_value ||
      activation_value > hierarchical_variable_groups->size()) {
    throw std::runtime_error("Activation variable must be a valid non-missing categorical variable.");
  }
  const std::vector<size_t>& active_variables =
      (*hierarchical_variable_groups)[static_cast<size_t>(activation_value) - 1];

  std::vector<std::vector<size_t>> frontiers;
  std::vector<size_t> current_frontier(1, 0);
  std::vector<size_t> inactive_variables;
  frontiers.push_back(current_frontier);
  size_t depth = 0;
  while (true) {
    std::vector<size_t> next_frontier;
    bool has_internal_nodes = false;
    for (size_t nodeID : current_frontier) {
      const bool is_terminal = child_nodeIDs[0][nodeID] == 0 &&
          child_nodeIDs[1][nodeID] == 0;
      if (is_terminal) {
        next_frontier.push_back(nodeID);
        continue;
      }

      has_internal_nodes = true;
      const size_t split_varID = split_varIDs[nodeID];
      const bool variable_active = split_varID == activation_variable_id ||
          std::find(active_variables.begin(), active_variables.end(), split_varID) !=
              active_variables.end();
      const double value = prediction_data->get_x(sampleID, split_varID);
      if (!variable_active) {
        if (inactive_variables.empty() ||
            std::find(inactive_variables.begin(), inactive_variables.end(), split_varID) ==
                inactive_variables.end()) {
          inactive_variables.push_back(split_varID);
        }
        if (inactive_variables.size() == 1 && first_projected_parent != 0 &&
            first_projected_parent->empty()) {
          *first_projected_parent = current_frontier;
          if (first_projected_parent_depth != 0) {
            *first_projected_parent_depth = depth;
          }
        }
        next_frontier.push_back(child_nodeIDs[0][nodeID]);
        next_frontier.push_back(child_nodeIDs[1][nodeID]);
      } else if (std::isnan(value)) {
        next_frontier.push_back(child_nodeIDs.size() > 2 && child_nodeIDs[2][nodeID] != 0 ?
            child_nodeIDs[2][nodeID] : child_nodeIDs[0][nodeID]);
      } else if (prediction_data->isOrderedVariable(split_varID)) {
        next_frontier.push_back(value <= split_values[nodeID] ?
            child_nodeIDs[0][nodeID] : child_nodeIDs[1][nodeID]);
      } else {
        const size_t factor_id = static_cast<size_t>(std::floor(value)) - 1;
        const size_t split_id = static_cast<size_t>(std::floor(split_values[nodeID]));
        next_frontier.push_back((split_id & (1ULL << factor_id)) ?
            child_nodeIDs[1][nodeID] : child_nodeIDs[0][nodeID]);
      }
    }
    if (!has_internal_nodes) {
      break;
    }
    std::sort(next_frontier.begin(), next_frontier.end());
    next_frontier.erase(std::unique(next_frontier.begin(), next_frontier.end()),
        next_frontier.end());
    frontiers.push_back(next_frontier);
    current_frontier.swap(next_frontier);
    ++depth;
  }
  if (inactive_split_varIDs != 0) {
    std::sort(inactive_variables.begin(), inactive_variables.end());
    *inactive_split_varIDs = std::move(inactive_variables);
  }
  return frontiers;
}

void TreeRegression::buildProjectedPredictionCells() {
  typedef std::pair<size_t, std::vector<size_t>> CellKey;
  typedef std::pair<std::vector<double>, std::vector<size_t>> CellSums;
  std::map<CellKey, CellSums> cells;
  const size_t num_activation_levels = hierarchical_variable_groups->size();
  for (size_t sampleID : sampleIDs) {
    const size_t activation_level = static_cast<size_t>(
        std::floor(data->get_x(sampleID, activation_variable_id))) - 1;
    const std::vector<std::vector<size_t>> frontiers =
        getProjectedFrontiers(sampleID, data);
    for (size_t depth = 0; depth < frontiers.size(); ++depth) {
      CellSums& cell =
          cells[CellKey(depth, frontiers[depth])];
      if (cell.first.empty()) {
        cell.first.resize(num_activation_levels, 0);
        cell.second.resize(num_activation_levels, 0);
      }
      cell.first[activation_level] += data->get_y(sampleID, 0);
      ++cell.second[activation_level];
    }
  }

  projected_prediction_cells.clear();
  projected_prediction_cells.reserve(cells.size());
  for (const auto& cell : cells) {
    projected_prediction_cells.push_back({cell.first.first, cell.first.second,
        cell.second.first, cell.second.second});
  }
  indexProjectedPredictionCells();
}

void TreeRegression::setProjectedPredictionCells(const std::vector<ProjectedCell>& cells) {
  projected_prediction_cells = cells;
  indexProjectedPredictionCells();
}

void TreeRegression::indexProjectedPredictionCells() {
  projected_prediction_cell_lookup.clear();
  for (size_t cell_idx = 0; cell_idx < projected_prediction_cells.size(); ++cell_idx) {
    const ProjectedCell& cell = projected_prediction_cells[cell_idx];
    projected_prediction_cell_lookup.emplace(
        std::make_pair(cell.depth, cell.frontier), cell_idx);
  }
}

const TreeRegression::ProjectedCell* TreeRegression::findProjectedPredictionCell(size_t depth,
    const std::vector<size_t>& frontier) const {
  const auto cell = projected_prediction_cell_lookup.find(std::make_pair(depth, frontier));
  if (cell == projected_prediction_cell_lookup.end()) {
    return nullptr;
  }
  return &projected_prediction_cells[cell->second];
}

void TreeRegression::finalizeTree() {
  if (splitrule == HIERARCHICAL_PROJECTED) {
    buildProjectedPredictionCells();
  }
}

void TreeRegression::predict(const Data* prediction_data, bool oob_prediction) {
  if (splitrule != HIERARCHICAL_PROJECTED) {
    Tree::predict(prediction_data, oob_prediction);
    return;
  }

  const size_t num_predictions = oob_prediction ?
      num_samples_oob : prediction_data->getNumRows();
  prediction_terminal_nodeIDs.resize(num_predictions, 0);
  projected_prediction_values.resize(num_predictions);
  projected_prediction_fallbacks.assign(num_predictions, false);
  for (size_t i = 0; i < num_predictions; ++i) {
    const size_t sampleID = oob_prediction ? oob_sampleIDs[i] : i;
    std::vector<size_t> inactive_split_varIDs;
    std::vector<size_t> first_projected_parent;
    size_t first_projected_parent_depth = 0;
    const std::vector<std::vector<size_t>> frontiers = getProjectedFrontiers(
        sampleID, prediction_data, &inactive_split_varIDs, &first_projected_parent,
        &first_projected_parent_depth);

    auto prediction_from_cell = [&](const ProjectedCell& cell, bool use_inactive_filter,
        double& prediction) {
      double response_sum = 0;
      size_t sample_count = 0;
      for (size_t level = 0; level < cell.sample_counts_by_activation.size(); ++level) {
        if (use_inactive_filter) {
          const std::vector<size_t>& active_variables = (*hierarchical_variable_groups)[level];
          bool has_required_variable = false;
          for (size_t variableID : inactive_split_varIDs) {
            if (std::find(active_variables.begin(), active_variables.end(), variableID) !=
                active_variables.end()) {
              has_required_variable = true;
              break;
            }
          }
          if (has_required_variable) {
            continue;
          }
        }
        response_sum += cell.response_sums_by_activation[level];
        sample_count += cell.sample_counts_by_activation[level];
      }
      if (sample_count == 0) {
        return false;
      }
      prediction = response_sum / static_cast<double>(sample_count);
      return true;
    };

    bool found = false;
    for (size_t depth = frontiers.size(); depth > 0; --depth) {
      const size_t cell_depth = depth - 1;
      const ProjectedCell* cell =
          findProjectedPredictionCell(cell_depth, frontiers[cell_depth]);
      if (cell != nullptr &&
          prediction_from_cell(*cell, true, projected_prediction_values[i])) {
        found = true;
        break;
      }
    }
    if (!found && !inactive_split_varIDs.empty()) {
      for (size_t depth = first_projected_parent_depth + 1; depth > 0; --depth) {
        const size_t cell_depth = depth - 1;
        const std::vector<size_t>& parent_frontier = cell_depth == first_projected_parent_depth ?
            first_projected_parent : frontiers[cell_depth];
        const ProjectedCell* cell =
            findProjectedPredictionCell(cell_depth, parent_frontier);
        if (cell != nullptr &&
            prediction_from_cell(*cell, false, projected_prediction_values[i])) {
          found = true;
          projected_prediction_fallbacks[i] = true;
          break;
        }
      }
    }
    if (!found) {
      throw std::runtime_error("No in-bag observations match a projected prediction region.");
    }
    if (!frontiers.empty() && !frontiers.back().empty()) {
      prediction_terminal_nodeIDs[i] = frontiers.back().front();
    }
  }
}

void TreeRegression::findBestSplitValueSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease) {

  // Create possible split values
  std::vector<double> possible_split_values;
  data->getAllValues(possible_split_values, sampleIDs, varID, start_pos[nodeID], end_pos[nodeID]);

  // Try next variable if all equal for this
  if (possible_split_values.size() < 2) {
    return;
  }

  const size_t num_splits = possible_split_values.size();
  if (memory_saving_splitting) {
    std::vector<double> sums_right(num_splits);
    std::vector<size_t> n_right(num_splits);
    findBestSplitValueSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
        possible_split_values, sums_right, n_right);
  } else {
    std::fill_n(sums.begin(), num_splits, 0);
    std::fill_n(counter.begin(), num_splits, 0);
    findBestSplitValueSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
        possible_split_values, sums, counter);
  }
}

void TreeRegression::findBestSplitValueSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
    std::vector<double>& sums, std::vector<size_t>& counter) {

  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    size_t idx = std::lower_bound(possible_split_values.begin(), possible_split_values.end(),
        data->get_x(sampleID, varID)) - possible_split_values.begin();

    sums[idx] += data->get_y(sampleID, 0);
    ++counter[idx];
  }

  size_t n_left = 0;
  double sum_left = 0;

  // Compute decrease of impurity for each split
  for (size_t i = 0; i < possible_split_values.size() - 1; ++i) {

    // Stop if nothing here
    if (counter[i] == 0) {
      continue;
    }

    n_left += counter[i];
    sum_left += sums[i];

    // Stop if right child empty
    size_t n_right = num_samples_node - n_left;
    if (n_right == 0) {
      break;
    }

    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }

    double sum_right = sum_node - sum_left;
    double decrease = sum_left * sum_left / (double) n_left + sum_right * sum_right / (double) n_right;

    // Regularization
    regularize(decrease, varID);

    // If better than before, use this
    if (decrease > best_decrease) {
      // Use mid-point split
      best_value = (possible_split_values[i] + possible_split_values[i + 1]) / 2;
      best_varID = varID;
      best_decrease = decrease;

      // Use smaller value if average is numerically the same as the larger value
      if (best_value == possible_split_values[i + 1]) {
        best_value = possible_split_values[i];
      }
    }
  }
}

void TreeRegression::findBestSplitValueLargeQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease) {

  // Set counters to 0
  size_t num_unique = data->getNumUniqueDataValues(varID);
  std::fill_n(counter.begin(), num_unique, 0);
  std::fill_n(sums.begin(), num_unique, 0);

  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    size_t index = data->getIndex(sampleID, varID);

    sums[index] += data->get_y(sampleID, 0);
    ++counter[index];
  }

  size_t n_left = 0;
  double sum_left = 0;

  // Compute decrease of impurity for each split
  for (size_t i = 0; i < num_unique - 1; ++i) {

    // Stop if nothing here
    if (counter[i] == 0) {
      continue;
    }

    n_left += counter[i];
    sum_left += sums[i];

    // Stop if right child empty
    size_t n_right = num_samples_node - n_left;
    if (n_right == 0) {
      break;
    }

    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }

    double sum_right = sum_node - sum_left;
    double decrease = sum_left * sum_left / (double) n_left + sum_right * sum_right / (double) n_right;

    // Regularization
    regularize(decrease, varID);

    // If better than before, use this
    if (decrease > best_decrease) {
      // Find next value in this node
      size_t j = i + 1;
      while (j < num_unique && counter[j] == 0) {
        ++j;
      }

      // Use mid-point split
      best_value = (data->getUniqueDataValue(varID, i) + data->getUniqueDataValue(varID, j)) / 2;
      best_varID = varID;
      best_decrease = decrease;

      // Use smaller value if average is numerically the same as the larger value
      if (best_value == data->getUniqueDataValue(varID, j)) {
        best_value = data->getUniqueDataValue(varID, i);
      }
    }
  }
}

void TreeRegression::findBestSplitValueUnordered(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease) {

  // Create possible split values
  std::vector<double> factor_levels;
  data->getAllValues(factor_levels, sampleIDs, varID, start_pos[nodeID], end_pos[nodeID]);

  // Try next variable if all equal for this
  if (factor_levels.size() < 2) {
    return;
  }

  // Number of possible splits is 2^num_levels
  size_t num_splits = (1ULL << factor_levels.size());

  // Compute decrease of impurity for each possible split
  // Split where all left (0) or all right (1) are excluded
  // The second half of numbers is just left/right switched the first half -> Exclude second half
  for (size_t local_splitID = 1; local_splitID < num_splits / 2; ++local_splitID) {

    // Compute overall splitID by shifting local factorIDs to global positions
    size_t splitID = 0;
    for (size_t j = 0; j < factor_levels.size(); ++j) {
      if ((local_splitID & (1ULL << j))) {
        double level = factor_levels[j];
        size_t factorID = floor(level) - 1;
        splitID = splitID | (1ULL << factorID);
      }
    }

    // Initialize
    double sum_right = 0;
    size_t n_right = 0;

    // Sum in right child
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      double response = data->get_y(sampleID, 0);
      double value = data->get_x(sampleID, varID);
      size_t factorID = floor(value) - 1;

      // If in right child, count
      // In right child, if bitwise splitID at position factorID is 1
      if ((splitID & (1ULL << factorID))) {
        ++n_right;
        sum_right += response;
      }
    }
    size_t n_left = num_samples_node - n_right;

    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }

    // Sum of squares
    double sum_left = sum_node - sum_right;
    double decrease = sum_left * sum_left / (double) n_left + sum_right * sum_right / (double) n_right;

    // Regularization
    regularize(decrease, varID);

    // If better than before, use this
    if (decrease > best_decrease) {
      best_value = splitID;
      best_varID = varID;
      best_decrease = decrease;
    }
  }
}

bool TreeRegression::findBestSplitMaxstat(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {

  size_t num_samples_node = end_pos[nodeID] - start_pos[nodeID];

  // Compute ranks
  std::vector<double> response;
  response.reserve(num_samples_node);
  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    response.push_back(data->get_y(sampleID, 0));
  }
  std::vector<double> ranks = rank(response);

  // Save split stats
  std::vector<double> pvalues;
  pvalues.reserve(possible_split_varIDs.size());
  std::vector<double> values;
  values.reserve(possible_split_varIDs.size());
  std::vector<double> candidate_varIDs;
  candidate_varIDs.reserve(possible_split_varIDs.size());
  std::vector<double> test_statistics;
  test_statistics.reserve(possible_split_varIDs.size());

  // Compute p-values
  for (auto& varID : possible_split_varIDs) {

    // Get all observations
    std::vector<double> x;
    x.reserve(num_samples_node);
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      x.push_back(data->get_x(sampleID, varID));
    }

    // Order by x
    std::vector<size_t> indices = order(x, false);
    //std::vector<size_t> indices = orderInData(data, sampleIDs[nodeID], varID, false);

    // Compute maximally selected rank statistics
    double best_maxstat;
    double best_split_value;
    maxstat(ranks, x, indices, best_maxstat, best_split_value, minprop, 1 - minprop);
    //maxstatInData(scores, data, sampleIDs[nodeID], varID, indices, best_maxstat, best_split_value, minprop, 1 - minprop);

    if (best_maxstat > -1) {
      // Compute number of samples left of cutpoints
      std::vector<size_t> num_samples_left = numSamplesLeftOfCutpoint(x, indices);
      //std::vector<size_t> num_samples_left = numSamplesLeftOfCutpointInData(data, sampleIDs[nodeID], varID, indices);

      // Compute p-values
      double pvalue_lau92 = maxstatPValueLau92(best_maxstat, minprop, 1 - minprop);
      double pvalue_lau94 = maxstatPValueLau94(best_maxstat, minprop, 1 - minprop, num_samples_node, num_samples_left);

      // Use minimum of Lau92 and Lau94
      double pvalue = std::min(pvalue_lau92, pvalue_lau94);

      // Save split stats
      pvalues.push_back(pvalue);
      values.push_back(best_split_value);
      candidate_varIDs.push_back(varID);
      test_statistics.push_back(best_maxstat);
    }
  }

  double adjusted_best_pvalue = std::numeric_limits<double>::max();
  size_t best_varID = 0;
  double best_value = 0;
  double best_maxstat = 0;

  if (pvalues.size() > 0) {
    // Adjust p-values with Benjamini/Hochberg
    std::vector<double> adjusted_pvalues = adjustPvalues(pvalues);

    // Use smallest p-value
    double min_pvalue = std::numeric_limits<double>::max();
    for (size_t i = 0; i < pvalues.size(); ++i) {
      if (pvalues[i] < min_pvalue) {
        min_pvalue = pvalues[i];
        best_varID = candidate_varIDs[i];
        best_value = values[i];
        adjusted_best_pvalue = adjusted_pvalues[i];
        best_maxstat = test_statistics[i];
      }
    }
  }

  // Stop if no good split found (this is terminal node).
  if (adjusted_best_pvalue > alpha) {
    return true;
  } else {
    // If not terminal node save best values
    split_varIDs[nodeID] = best_varID;
    split_values[nodeID] = best_value;
    
    // Save split statistics
    if (save_node_stats) {
      split_stats[nodeID] = best_maxstat;
    }

    // Compute decrease of impurity for this node and add to variable importance if needed
    if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
      addImpurityImportance(nodeID, best_varID, best_maxstat);
    }

    return false;
  }
}

bool TreeRegression::findBestSplitExtraTrees(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {

  size_t num_samples_node = end_pos[nodeID] - start_pos[nodeID];
  double best_decrease = -1;
  size_t best_varID = 0;
  double best_value = 0;

  // Compute sum of responses in node
  double sum_node = sumNodeResponse(nodeID);

  // Stop early if no split posssible
  if (num_samples_node >= 2 * (*min_bucket)[0]) {
  
    // For all possible split variables
    for (auto& varID : possible_split_varIDs) {

      // Find best split value, if ordered consider all values as split values, else all 2-partitions
      if (data->isOrderedVariable(varID)) {
        findBestSplitValueExtraTrees(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease);
      } else {
        findBestSplitValueExtraTreesUnordered(nodeID, varID, sum_node, num_samples_node, best_value, best_varID,
            best_decrease);
      }
    }
  }

  // Stop if no good split found
  if (best_decrease < 0) {
    return true;
  }

  // Save best values
  split_varIDs[nodeID] = best_varID;
  split_values[nodeID] = best_value;
  
  // Save split statistics
  if (save_node_stats) {
    split_stats[nodeID] = best_decrease;
  }

  // Compute decrease of impurity for this node and add to variable importance if needed
  if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
    addImpurityImportance(nodeID, best_varID, best_decrease);
  }

  // Regularization
  saveSplitVarID(best_varID);

  return false;
}

void TreeRegression::findBestSplitValueExtraTrees(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease) {

  // Get min/max values of covariate in node
  double min;
  double max;
  data->getMinMaxValues(min, max, sampleIDs, varID, start_pos[nodeID], end_pos[nodeID]);

  // Try next variable if all equal for this
  if (min == max) {
    return;
  }

  // Create possible split values: Draw randomly between min and max
  std::vector<double> possible_split_values;
  std::uniform_real_distribution<double> udist(min, max);
  possible_split_values.reserve(num_random_splits);
  for (size_t i = 0; i < num_random_splits; ++i) {
    possible_split_values.push_back(udist(random_number_generator));
  }
  if (num_random_splits > 1) {
    std::sort(possible_split_values.begin(), possible_split_values.end());
  }

  const size_t num_splits = possible_split_values.size();
  if (memory_saving_splitting) {
    std::vector<double> sums_right(num_splits);
    std::vector<size_t> n_right(num_splits);
    findBestSplitValueExtraTrees(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
        possible_split_values, sums_right, n_right);
  } else {
    std::fill_n(sums.begin(), num_splits, 0);
    std::fill_n(counter.begin(), num_splits, 0);
    findBestSplitValueExtraTrees(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
        possible_split_values, sums, counter);
  }
}

void TreeRegression::findBestSplitValueExtraTrees(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
    std::vector<double>& sums_right, std::vector<size_t>& n_right) {
  const size_t num_splits = possible_split_values.size();

  // Sum in right child and possbile split
  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    double value = data->get_x(sampleID, varID);
    double response = data->get_y(sampleID, 0);

    // Count samples until split_value reached
    for (size_t i = 0; i < num_splits; ++i) {
      if (value > possible_split_values[i]) {
        ++n_right[i];
        sums_right[i] += response;
      } else {
        break;
      }
    }
  }

  // Compute decrease of impurity for each possible split
  for (size_t i = 0; i < num_splits; ++i) {

    // Stop if one child empty
    size_t n_left = num_samples_node - n_right[i];
    if (n_left == 0 || n_right[i] == 0) {
      continue;
    }

    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right[i] < (*min_bucket)[0]) {
      continue;
    }

    double sum_right = sums_right[i];
    double sum_left = sum_node - sum_right;
    double decrease = sum_left * sum_left / (double) n_left + sum_right * sum_right / (double) n_right[i];

    // Regularization
    regularize(decrease, varID);

    // If better than before, use this
    if (decrease > best_decrease) {
      best_value = possible_split_values[i];
      best_varID = varID;
      best_decrease = decrease;
    }
  }
}

void TreeRegression::findBestSplitValueExtraTreesUnordered(size_t nodeID, size_t varID, double sum_node,
    size_t num_samples_node, double& best_value, size_t& best_varID, double& best_decrease) {

  size_t num_unique_values = data->getNumUniqueDataValues(varID);

  // Get all factor indices in node
  std::vector<bool> factor_in_node(num_unique_values, false);
  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    size_t index = data->getIndex(sampleID, varID);
    factor_in_node[index] = true;
  }

  // Vector of indices in and out of node
  std::vector<size_t> indices_in_node;
  std::vector<size_t> indices_out_node;
  indices_in_node.reserve(num_unique_values);
  indices_out_node.reserve(num_unique_values);
  for (size_t i = 0; i < num_unique_values; ++i) {
    if (factor_in_node[i]) {
      indices_in_node.push_back(i);
    } else {
      indices_out_node.push_back(i);
    }
  }

  // Generate num_random_splits splits
  for (size_t i = 0; i < num_random_splits; ++i) {
    std::vector<size_t> split_subset;
    split_subset.reserve(num_unique_values);

    // Draw random subsets, sample all partitions with equal probability
    if (indices_in_node.size() > 1) {
      size_t num_partitions = (2ULL << (indices_in_node.size() - 1ULL)) - 2ULL; // 2^n-2 (don't allow full or empty)
      std::uniform_int_distribution<size_t> udist(1, num_partitions);
      size_t splitID_in_node = udist(random_number_generator);
      for (size_t j = 0; j < indices_in_node.size(); ++j) {
        if ((splitID_in_node & (1ULL << j)) > 0) {
          split_subset.push_back(indices_in_node[j]);
        }
      }
    }
    if (indices_out_node.size() > 1) {
      size_t num_partitions = (2ULL << (indices_out_node.size() - 1ULL)) - 1ULL; // 2^n-1 (allow full or empty)
      std::uniform_int_distribution<size_t> udist(0, num_partitions);
      size_t splitID_out_node = udist(random_number_generator);
      for (size_t j = 0; j < indices_out_node.size(); ++j) {
        if ((splitID_out_node & (1ULL << j)) > 0) {
          split_subset.push_back(indices_out_node[j]);
        }
      }
    }

    // Assign union of the two subsets to right child
    size_t splitID = 0;
    for (auto& idx : split_subset) {
      splitID |= 1ULL << idx;
    }

    // Initialize
    double sum_right = 0;
    size_t n_right = 0;

    // Sum in right child
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      double response = data->get_y(sampleID, 0);
      double value = data->get_x(sampleID, varID);
      size_t factorID = floor(value) - 1;

      // If in right child, count
      // In right child, if bitwise splitID at position factorID is 1
      if ((splitID & (1ULL << factorID))) {
        ++n_right;
        sum_right += response;
      }
    }
    size_t n_left = num_samples_node - n_right;

    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }

    // Sum of squares
    double sum_left = sum_node - sum_right;
    double decrease = sum_left * sum_left / (double) n_left + sum_right * sum_right / (double) n_right;

    // Regularization
    regularize(decrease, varID);

    // If better than before, use this
    if (decrease > best_decrease) {
      best_value = splitID;
      best_varID = varID;
      best_decrease = decrease;
    }
  }
}

bool TreeRegression::findBestSplitBeta(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {

  size_t num_samples_node = end_pos[nodeID] - start_pos[nodeID];
  double best_decrease = -std::numeric_limits<double>::infinity();
  size_t best_varID = 0;
  double best_value = 0;

  // Compute sum of responses in node
  double sum_node = sumNodeResponse(nodeID);

  // Stop early if no split posssible
  if (num_samples_node >= 2 * (*min_bucket)[0]) {

    // For all possible split variables find best split value
    for (auto& varID : possible_split_varIDs) {
      findBestSplitValueBeta(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease);
    }
  }

  // Stop if no good split found
  if (std::isinf(-best_decrease)) {
    return true;
  }

  // Save best values
  split_varIDs[nodeID] = best_varID;
  split_values[nodeID] = best_value;
  
  // Save split statistics
  if (save_node_stats) {
    split_stats[nodeID] = best_decrease;
  }

  // Compute decrease of impurity for this node and add to variable importance if needed
  if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
    addImpurityImportance(nodeID, best_varID, best_decrease);
  }

  // Regularization
  saveSplitVarID(best_varID);

  return false;
}

void TreeRegression::findBestSplitValueBeta(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease) {

  // Create possible split values
  std::vector<double> possible_split_values;
  data->getAllValues(possible_split_values, sampleIDs, varID, start_pos[nodeID], end_pos[nodeID]);

  // Try next variable if all equal for this
  if (possible_split_values.size() < 2) {
    return;
  }

  // -1 because no split possible at largest value
  size_t num_splits = possible_split_values.size() - 1;
  if (memory_saving_splitting) {
    std::vector<double> sums_right(num_splits);
    std::vector<size_t> n_right(num_splits);
    findBestSplitValueBeta(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
        possible_split_values, sums_right, n_right);
  } else {
    std::fill_n(sums.begin(), num_splits, 0);
    std::fill_n(counter.begin(), num_splits, 0);
    findBestSplitValueBeta(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
        possible_split_values, sums, counter);
  }
}

void TreeRegression::findBestSplitValueBeta(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
    double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
    std::vector<double>& sums_right, std::vector<size_t>& n_right) {
  // -1 because no split possible at largest value
  const size_t num_splits = possible_split_values.size() - 1;

  // Sum in right child and possbile split
  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    double value = data->get_x(sampleID, varID);
    double response = data->get_y(sampleID, 0);

    // Count samples until split_value reached
    for (size_t i = 0; i < num_splits; ++i) {
      if (value > possible_split_values[i]) {
        ++n_right[i];
        sums_right[i] += response;
      } else {
        break;
      }
    }
  }

  // Compute LogLik of beta distribution for each possible split
  for (size_t i = 0; i < num_splits; ++i) {

    // Stop if one child too small
    size_t n_left = num_samples_node - n_right[i];
    if (n_left < 2 || n_right[i] < 2) {
      continue;
    }

    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right[i] < (*min_bucket)[0]) {
      continue;
    }

    // Compute mean
    double sum_right = sums_right[i];
    double mean_right = sum_right / (double) n_right[i];
    double sum_left = sum_node - sum_right;
    double mean_left = sum_left / (double) n_left;

    // Compute variance
    double var_right = 0;
    double var_left = 0;
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      double value = data->get_x(sampleID, varID);
      double response = data->get_y(sampleID, 0);

      if (value > possible_split_values[i]) {
        var_right += (response - mean_right) * (response - mean_right);
      } else {
        var_left += (response - mean_left) * (response - mean_left);
      }
    }
    var_right /= (double) n_right[i] - 1;
    var_left /= (double) n_left - 1;

    // Stop if zero variance
    if (var_right < std::numeric_limits<double>::epsilon() || var_left < std::numeric_limits<double>::epsilon()) {
      continue;
    }

    // Compute phi for beta distribution
    double phi_right = mean_right * (1 - mean_right) / var_right - 1;
    double phi_left = mean_left * (1 - mean_left) / var_left - 1;

    // Compute LogLik of beta distribution
    double beta_loglik_right = 0;
    double beta_loglik_left = 0;
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      double value = data->get_x(sampleID, varID);
      double response = data->get_y(sampleID, 0);

      if (value > possible_split_values[i]) {
        beta_loglik_right += betaLogLik(response, mean_right, phi_right);
      } else {
        beta_loglik_left += betaLogLik(response, mean_left, phi_left);
      }
    }

    // Split statistic is sum of both log-likelihoods
    double decrease = beta_loglik_right + beta_loglik_left;

    // Stop if no result
    if (std::isnan(decrease)) {
      continue;
    }

    // Regularization (negative values)
    regularizeNegative(decrease, varID);

    // If better than before, use this
    if (decrease > best_decrease) {
      best_value = (possible_split_values[i] + possible_split_values[i + 1]) / 2;
      best_varID = varID;
      best_decrease = decrease;

      // Use smaller value if average is numerically the same as the larger value
      if (best_value == possible_split_values[i + 1]) {
        best_value = possible_split_values[i];
      }
    }
  }
}

bool TreeRegression::findBestSplitPoisson(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {
  
  size_t num_samples_node = end_pos[nodeID] - start_pos[nodeID];
  double best_decrease = -std::numeric_limits<double>::infinity();
  size_t best_varID = 0;
  double best_value = 0;
  
  // Compute sum of responses in node
  double sum_node = sumNodeResponse(nodeID);
  
  // Stop early if no split posssible
  if (num_samples_node >= 2 * (*min_bucket)[0]) {
    
    // For all possible split variables find best split value
    for (auto& varID : possible_split_varIDs) {
      findBestSplitValuePoissonSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID,
                                      best_decrease);
    }
  }
  
  // Stop if no good split found
  if (std::isinf(-best_decrease)) {
    return true;
  }
  
  // Save best values
  split_varIDs[nodeID] = best_varID;
  split_values[nodeID] = best_value;
  
  // Compute decrease of impurity for this node and add to variable importance if needed
  if (importance_mode == IMP_GINI || importance_mode == IMP_GINI_CORRECTED) {
    addImpurityImportance(nodeID, best_varID, best_decrease);
  }
  
  // Regularization
  saveSplitVarID(best_varID);
  
  return false;
}

void TreeRegression::findBestSplitValuePoissonSmallQ(size_t nodeID, size_t varID, double sum_node,
                                                     size_t num_samples_node, double& best_value, size_t& best_varID, double& best_decrease) {
  
  // Create possible split values
  std::vector<double> possible_split_values;
  data->getAllValues(possible_split_values, sampleIDs, varID, start_pos[nodeID], end_pos[nodeID]);
  
  // Try next variable if all equal for this
  if (possible_split_values.size() < 2) {
    return;
  }
  
  // -1 because no split possible at largest value
  const size_t num_splits = possible_split_values.size() - 1;
  if (memory_saving_splitting) {
    std::vector<double> sums_right(num_splits);
    std::vector<size_t> n_right(num_splits);
    findBestSplitValuePoissonSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
                                    possible_split_values, sums_right, n_right);
  } else {
    std::fill_n(sums.begin(), num_splits, 0);
    std::fill_n(counter.begin(), num_splits, 0);
    findBestSplitValuePoissonSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
                                    possible_split_values, sums, counter);
  }
}

void TreeRegression::findBestSplitValuePoissonSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                                     double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
                                                     std::vector<double>& sums, std::vector<size_t>& counter) {
  
  // Sum and sample count for possbile splits
  for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
    size_t sampleID = sampleIDs[pos];
    size_t idx = std::lower_bound(possible_split_values.begin(), possible_split_values.end(),
                                  data->get_x(sampleID, varID)) - possible_split_values.begin();
    
    sums[idx] += data->get_y(sampleID, 0);
    ++counter[idx];
  }
  
  size_t n_left = 0;
  double sum_left = 0;
  
  // Compute decrease in Poisson deviance for each possible split
  for (size_t i = 0; i < possible_split_values.size() - 1; ++i) {
    
    // Stop if nothing here
    if (counter[i] == 0) {
      continue;
    }
    
    n_left += counter[i];
    sum_left += sums[i];
    
    // Stop if right child empty
    size_t n_right = num_samples_node - n_left;
    if (n_right == 0) {
      break;
    }
    
    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }
    
    // Compute mean
    double sum_right = sum_node - sum_left;
    double mean_right = sum_right / (double) n_right;
    double mean_left = sum_left / (double) n_left;
    
    // Poisson deviance = 2 * (y_true * log(y_true/y_pred) + y_pred - y_true)
    // decrease = - 1/2 * (sum_left(poisson_deviance) + sum_right(poisson_deviance))
    //          = + sum_left(y) * log(mean_left) + sum_right(y) * log(mean_right) + const + 0
    // The smaller the deviance, the better => the larger the decrease, the better.
    double decrease = xlogy(sum_left, mean_left) + xlogy(sum_right, mean_right);
    
    // Stop if no result
    if (std::isnan(decrease)) {
      continue;
    }
    
    // Regularization
    if (decrease > 0) {
      regularize(decrease, varID);
    } else {
      regularizeNegative(decrease, varID);
    }
    
    // If better than before, use this
    if (decrease > best_decrease) {
      best_value = (possible_split_values[i] + possible_split_values[i + 1]) / 2;
      best_varID = varID;
      best_decrease = decrease;
      
      // Use smaller value if average is numerically the same as the larger value
      if (best_value == possible_split_values[i + 1]) {
        best_value = possible_split_values[i];
      }
    }
  }
}

void TreeRegression::findBestSplitValueNanSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                                 double& best_value, size_t& best_varID, double& best_decrease) {
  
  // Create possible split values
  std::vector<double> possible_split_values;
  data->getAllValues(possible_split_values, sampleIDs, varID, start_pos[nodeID], end_pos[nodeID]);
  
  // Try next variable if all equal for this
  if (possible_split_values.size() < 2) {
    return;
  }
  
  const size_t num_splits = possible_split_values.size();
  if (memory_saving_splitting) {
    std::vector<double> sums_right(num_splits);
    std::vector<size_t> n_right(num_splits);
    findBestSplitValueSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
                             possible_split_values, sums_right, n_right);
  } else {
    std::fill_n(sums.begin(), num_splits, 0);
    std::fill_n(counter.begin(), num_splits, 0);
    findBestSplitValueSmallQ(nodeID, varID, sum_node, num_samples_node, best_value, best_varID, best_decrease,
                             possible_split_values, sums, counter);
  }
}

void TreeRegression::findBestSplitValueNanSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                                 double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
                                                 std::vector<double>& sums, std::vector<size_t>& counter) {
  
  // Counters without NaNs
  double sum_nan = 0;
  size_t num_samples_node_nan = 0;
  
  size_t last_index = possible_split_values.size() - 1;
  if (std::isnan(possible_split_values[last_index])) {
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      
      if (std::isnan(data->get_x(sampleID, varID))) {
        sum_nan += data->get_y(sampleID, 0);
        ++num_samples_node_nan;
      } else {
        size_t idx = std::lower_bound(possible_split_values.begin(), possible_split_values.end(),
                                      data->get_x(sampleID, varID)) - possible_split_values.begin();
        
        sums[idx] += data->get_y(sampleID, 0);
        ++counter[idx];
      }
    }
  } else {
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      size_t idx = std::lower_bound(possible_split_values.begin(), possible_split_values.end(),
                                    data->get_x(sampleID, varID)) - possible_split_values.begin();
      
      sums[idx] += data->get_y(sampleID, 0);
      ++counter[idx];
    }
  }
  
  size_t n_left = 0;
  double sum_left = 0;
  
  // Compute decrease of impurity for each split
  for (size_t i = 0; i < possible_split_values.size() - 1; ++i) {
    
    // Stop if nothing here
    if (counter[i] == 0) {
      continue;
    }
    
    n_left += counter[i];
    sum_left += sums[i];
    
    // Stop if right child empty
    size_t n_right = num_samples_node - num_samples_node_nan - n_left;
    if (n_right == 0) {
      break;
    }
    
    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }
    
    double sum_right = sum_node - sum_left - sum_nan;

    double decrease_nanleft = (sum_left + sum_nan) * (sum_left + sum_nan)  / (double) (n_left + num_samples_node_nan) + sum_right * sum_right / (double) n_right;
    double decrease_nanright = sum_left * sum_left / (double) n_left + (sum_right + sum_nan)  * (sum_right + sum_nan)  / (double) (n_right + num_samples_node_nan);
    
    double decrease;
    if (decrease_nanright > decrease_nanleft) {
      decrease = decrease_nanright;
    } else {
      decrease = decrease_nanleft;
    }
    
    // Regularization
    regularize(decrease, varID);
    
    // If better than before, use this
    if (decrease > best_decrease) {
      // Use mid-point split
      best_value = (possible_split_values[i] + possible_split_values[i + 1]) / 2;
      best_varID = varID;
      best_decrease = decrease;
      
      if (decrease_nanright > decrease_nanleft) {
        nan_go_right = true;
      } else {
        nan_go_right = false;
      }
      
      // Use smaller value if average is numerically the same as the larger value
      if (best_value == possible_split_values[i + 1]) {
        best_value = possible_split_values[i];
      }
    }
  }
}

void TreeRegression::findBestSplitValueNanLargeQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                                 double& best_value, size_t& best_varID, double& best_decrease) {
  
  // Set counters to 0
  size_t num_unique = data->getNumUniqueDataValues(varID);
  std::fill_n(counter.begin(), num_unique, 0);
  std::fill_n(sums.begin(), num_unique, 0);
  
  // Counters without NaNs
  double sum_nan = 0;
  size_t num_samples_node_nan = 0;
  
  size_t last_index = data->getNumUniqueDataValues(varID) - 1;
  if (std::isnan(data->getUniqueDataValue(varID, last_index))) {
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      
      if (std::isnan(data->get_x(sampleID, varID))) {
        sum_nan += data->get_y(sampleID, 0);
        ++num_samples_node_nan;
      } else {
        size_t index = data->getIndex(sampleID, varID);
        sums[index] += data->get_y(sampleID, 0);
        ++counter[index];
      }
    }
  } else {
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      size_t sampleID = sampleIDs[pos];
      size_t index = data->getIndex(sampleID, varID);
      
      sums[index] += data->get_y(sampleID, 0);
      ++counter[index];
    }
  }
  
  
  size_t n_left = 0;
  double sum_left = 0;
  
  // Compute decrease of impurity for each split
  for (size_t i = 0; i < num_unique - 1; ++i) {
    
    // Stop if nothing here
    if (counter[i] == 0) {
      continue;
    }
    
    n_left += counter[i];
    sum_left += sums[i];
    
    // Stop if right child empty
    size_t n_right = num_samples_node - num_samples_node_nan - n_left;
    if (n_right == 0) {
      break;
    }
    
    // Stop if minimal bucket size reached
    if (n_left < (*min_bucket)[0] || n_right < (*min_bucket)[0]) {
      continue;
    }
    
    double sum_right = sum_node - sum_left;

    double decrease_nanleft = (sum_left + sum_nan) * (sum_left + sum_nan)  / (double) (n_left + num_samples_node_nan) + sum_right * sum_right / (double) n_right;
    double decrease_nanright = sum_left * sum_left / (double) n_left + (sum_right + sum_nan)  * (sum_right + sum_nan)  / (double) (n_right + num_samples_node_nan);
    
    double decrease;
    if (decrease_nanright > decrease_nanleft) {
      decrease = decrease_nanright;
    } else {
      decrease = decrease_nanleft;
    }
    
    // Regularization
    regularize(decrease, varID);
    
    // If better than before, use this
    if (decrease > best_decrease) {
      // Find next value in this node
      size_t j = i + 1;
      while (j < num_unique && counter[j] == 0) {
        ++j;
      }
      
      // Use mid-point split
      best_value = (data->getUniqueDataValue(varID, i) + data->getUniqueDataValue(varID, j)) / 2;
      best_varID = varID;
      best_decrease = decrease;
      
      if (decrease_nanright > decrease_nanleft) {
        nan_go_right = true;
      } else {
        nan_go_right = false;
      }
      
      // Use smaller value if average is numerically the same as the larger value
      if (best_value == data->getUniqueDataValue(varID, j)) {
        best_value = data->getUniqueDataValue(varID, i);
      }
    }
  }
}

void TreeRegression::addImpurityImportance(size_t nodeID, size_t varID, double decrease) {

  if (splitrule == HIERARCHICAL_PROJECTED) {
    size_t tempvarID = data->getUnpermutedVarID(varID);
    (*variable_importance)[tempvarID] += decrease;
    return;
  }

  size_t num_samples_node = splitrule == HIERARCHICAL_PROJECTED ?
      projected_node_samples[nodeID].size() : end_pos[nodeID] - start_pos[nodeID];

  double best_decrease = decrease;
  if (splitrule != MAXSTAT) {
    double sum_node = sumNodeResponse(nodeID);
    double impurity_node = (sum_node * sum_node / (double) num_samples_node);

    // Account for the regularization
    regularize(impurity_node, varID);

    best_decrease = decrease - impurity_node;
  }

  // No variable importance for no split variables
  size_t tempvarID = data->getUnpermutedVarID(varID);

  // Subtract if corrected importance and permuted variable, else add
  if (importance_mode == IMP_GINI_CORRECTED && varID >= data->getNumCols()) {
    (*variable_importance)[tempvarID] -= best_decrease;
  } else {
    (*variable_importance)[tempvarID] += best_decrease;
  }
}

} // namespace ranger
