/*-------------------------------------------------------------------------------
 This file is part of ranger.

 Copyright (c) [2014-2018] [Marvin N. Wright]

 This software may be modified and distributed under the terms of the MIT license.

 Please note that the C++ core of ranger is distributed under MIT license and the
 R package "ranger" under GPL3 license.
 #-------------------------------------------------------------------------------*/

#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <cmath>

#include "Tree.h"
#include "utility.h"

namespace ranger {

Tree::Tree() :
    mtry(0), num_samples(0), num_samples_oob(0), min_node_size(0), min_bucket(0), deterministic_varIDs(0), split_select_weights(0), case_weights(
        0), manual_inbag(0), oob_sampleIDs(0), save_node_stats(false), num_samples_nodes(0), node_predictions(0),
        holdout(false), keep_inbag(false), data(0), regularization_factor(0), regularization_usedepth(false),
        split_varIDs_used(0), variable_importance(0), importance_mode(DEFAULT_IMPORTANCE_MODE), sample_with_replacement(
        true), sample_fraction(0), memory_saving_splitting(false), splitrule(DEFAULT_SPLITRULE), alpha(DEFAULT_ALPHA), minprop(
        DEFAULT_MINPROP), poisson_tau(DEFAULT_POISSON_TAU), num_random_splits(DEFAULT_NUM_RANDOM_SPLITS), max_depth(DEFAULT_MAXDEPTH), depth(0), last_left_nodeID(
        0), activation_variable_id(std::numeric_limits<size_t>::max()), hierarchical_variable_groups(0),
        mtry_was_default(false), mtry_default_round_up(false), hierarchical_activation_split(false), default_min_node_size(0), default_min_bucket(0),
        default_max_depth(DEFAULT_MAXDEPTH), hierarchical_min_node_size(1, 0), hierarchical_min_bucket(1, 1) {
}

Tree::Tree(std::vector<std::vector<size_t>>& child_nodeIDs, std::vector<size_t>& split_varIDs,
    std::vector<double>& split_values) :
    mtry(0), num_samples(0), num_samples_oob(0), min_node_size(0), min_bucket(0), deterministic_varIDs(0), split_select_weights(0), case_weights(
        0), manual_inbag(0), split_varIDs(split_varIDs), split_values(split_values), child_nodeIDs(child_nodeIDs), oob_sampleIDs(
        0), save_node_stats(false), num_samples_nodes(0), node_predictions(0), 
        holdout(false), keep_inbag(false), data(0), regularization_factor(0), regularization_usedepth(false), split_varIDs_used(
        0), variable_importance(0), importance_mode(DEFAULT_IMPORTANCE_MODE), sample_with_replacement(true), sample_fraction(
        0), memory_saving_splitting(false), splitrule(DEFAULT_SPLITRULE), alpha(DEFAULT_ALPHA), minprop(
        DEFAULT_MINPROP), poisson_tau(DEFAULT_POISSON_TAU), num_random_splits(DEFAULT_NUM_RANDOM_SPLITS), max_depth(DEFAULT_MAXDEPTH), depth(0), last_left_nodeID(
        0), activation_variable_id(std::numeric_limits<size_t>::max()), hierarchical_variable_groups(0),
        mtry_was_default(false), mtry_default_round_up(false), hierarchical_activation_split(false), default_min_node_size(0), default_min_bucket(0),
        default_max_depth(DEFAULT_MAXDEPTH), hierarchical_min_node_size(1, 0), hierarchical_min_bucket(1, 1) {
}

void Tree::init(const Data* data, uint mtry, size_t num_samples, uint seed, std::vector<size_t>* deterministic_varIDs,
    std::vector<double>* split_select_weights, ImportanceMode importance_mode, std::vector<uint>* min_node_size, std::vector<uint>* min_bucket,
    bool sample_with_replacement, bool memory_saving_splitting, SplitRule splitrule, std::vector<double>* case_weights,
    std::vector<size_t>* manual_inbag, bool keep_inbag, std::vector<double>* sample_fraction, double alpha,
    double minprop, double poisson_tau, bool holdout, uint num_random_splits, uint max_depth, std::vector<double>* regularization_factor,
    bool regularization_usedepth, std::vector<bool>* split_varIDs_used, bool save_node_stats,
    size_t activation_variable_id, const std::vector<std::vector<size_t>>* hierarchical_variable_groups,
    bool mtry_was_default, bool mtry_default_round_up) {

  this->data = data;
  this->mtry = mtry;
  this->num_samples = num_samples;
  this->memory_saving_splitting = memory_saving_splitting;
  this->save_node_stats = save_node_stats;

  // Create root node, assign bootstrap sample and oob samples
  child_nodeIDs.push_back(std::vector<size_t>());
  child_nodeIDs.push_back(std::vector<size_t>());
  if (data->hasNA()) {
    child_nodeIDs.push_back(std::vector<size_t>());
  }
  createEmptyNode();

  // Initialize random number generator and set seed
  random_number_generator.seed(seed);

  this->deterministic_varIDs = deterministic_varIDs;
  this->split_select_weights = split_select_weights;
  this->importance_mode = importance_mode;
  this->min_node_size = min_node_size;
  this->min_bucket = min_bucket;
  this->default_min_node_size = min_node_size;
  this->default_min_bucket = min_bucket;
  this->sample_with_replacement = sample_with_replacement;
  this->splitrule = splitrule;
  this->case_weights = case_weights;
  this->manual_inbag = manual_inbag;
  this->keep_inbag = keep_inbag;
  this->sample_fraction = sample_fraction;
  this->holdout = holdout;
  this->alpha = alpha;
  this->minprop = minprop;
  this->poisson_tau = poisson_tau;
  this->num_random_splits = num_random_splits;
  this->max_depth = max_depth;
  this->default_max_depth = max_depth;
  this->regularization_factor = regularization_factor;
  this->regularization_usedepth = regularization_usedepth;
  this->split_varIDs_used = split_varIDs_used;
  this->activation_variable_id = activation_variable_id;
  this->hierarchical_variable_groups = hierarchical_variable_groups;
  this->mtry_was_default = mtry_was_default;
  this->mtry_default_round_up = mtry_default_round_up;

  // Regularization
  if (regularization_factor->size() > 0) {
    regularization = true;
  } else {
    regularization = false;
  }
}

void Tree::grow(std::vector<double>* variable_importance) {
  // Allocate memory for tree growing
  allocateMemory();
  
  this->variable_importance = variable_importance;

  // Bootstrap, dependent if weighted or not and with or without replacement
  if (!case_weights->empty()) {
    if (sample_with_replacement) {
      bootstrapWeighted();
    } else {
      bootstrapWithoutReplacementWeighted();
    }
  } else if (sample_fraction->size() > 1) {
    if (sample_with_replacement) {
      bootstrapClassWise();
    } else {
      bootstrapWithoutReplacementClassWise();
    }
  } else if (!manual_inbag->empty()) {
    setManualInbag();
  } else {
    if (sample_with_replacement) {
      bootstrap();
    } else {
      bootstrapWithoutReplacement();
    }
  }

  // Init start and end positions
  start_pos[0] = 0;
  end_pos[0] = sampleIDs.size();
  if (splitrule == HIERARCHICAL_PROJECTED) {
    projected_node_samples[0] = sampleIDs;
  }

  // While not all nodes terminal, split next node
  size_t num_open_nodes = 1;
  size_t i = 0;
  depth = 0;
  while (num_open_nodes > 0) {
    // Split node
    bool is_terminal_node = splitNode(i);
    if (is_terminal_node) {
      --num_open_nodes;
    } else {
      ++num_open_nodes;
      if (i >= last_left_nodeID) {
        // If new level, increase depth
        // (left_node saves left-most node in current level, new level reached if that node is splitted)
        last_left_nodeID = split_varIDs.size() - 2;
        ++depth;
      }
    }
    ++i;
  }

  finalizeTree();

  if (importance_mode != IMP_SOBOL_MDA && importance_mode != IMP_HIERARCHICAL_SOBOL_MDA &&
      importance_mode != IMP_SOBOL_MDA_OOB_IMPUTED) {
    sampleIDs.clear();
  }

  projected_node_samples.clear();
  projected_node_samples.shrink_to_fit();
  sampleIDs.shrink_to_fit();
  cleanUpInternal();
}

void Tree::predict(const Data* prediction_data, bool oob_prediction) {
  
  size_t num_samples_predict;
  if (oob_prediction) {
    num_samples_predict = num_samples_oob;
  } else {
    num_samples_predict = prediction_data->getNumRows();
  }

  prediction_terminal_nodeIDs.resize(num_samples_predict, 0);

  bool any_na = prediction_data->hasNA();

  // For each sample start in root, drop down the tree and return final value
  for (size_t i = 0; i < num_samples_predict; ++i) {
    size_t sample_idx;
    if (oob_prediction) {
      sample_idx = oob_sampleIDs[i];
    } else {
      sample_idx = i;
    }
    size_t nodeID = 0;
    while (1) {

      // Break if terminal node
      if (child_nodeIDs[0][nodeID] == 0 && child_nodeIDs[1][nodeID] == 0) {
        break;
      }

      // Move to child
      size_t split_varID = split_varIDs[nodeID];

      double value = prediction_data->get_x(sample_idx, split_varID);
      if (prediction_data->isOrderedVariable(split_varID)) {
        if (any_na && std::isnan(value)) {
          if (child_nodeIDs.size() >= 3 && child_nodeIDs[2][nodeID] > 0) {
            // Move to default child
            nodeID = child_nodeIDs[2][nodeID];
          } else {
            // Move to left child
            nodeID = child_nodeIDs[0][nodeID];
          }
        } else {
          if (value <= split_values[nodeID]) {
            // Move to left child
            nodeID = child_nodeIDs[0][nodeID];
          } else {
            // Move to right child
            nodeID = child_nodeIDs[1][nodeID];
          }
        }
        
      } else {
        size_t factorID = floor(value) - 1;
        size_t splitID = floor(split_values[nodeID]);

        // Left if 0 found at position factorID
        if (!(splitID & (1ULL << factorID))) {
          // Move to left child
          nodeID = child_nodeIDs[0][nodeID];
        } else {
          // Move to right child
          nodeID = child_nodeIDs[1][nodeID];
        }
      }
    }

    prediction_terminal_nodeIDs[i] = nodeID;
  }
}

void Tree::computePermutationImportance(std::vector<double>& forest_importance, std::vector<double>& forest_variance,
    std::vector<double>& forest_importance_casewise) {

  size_t num_independent_variables = data->getNumCols();

  // Compute normal prediction accuracy for each tree. Predictions already computed..
  double accuracy_normal;
  std::vector<double> prederr_normal_casewise;
  std::vector<double> prederr_shuf_casewise;
  if (importance_mode == IMP_PERM_CASEWISE) {
    prederr_normal_casewise.resize(num_samples_oob, 0);
    prederr_shuf_casewise.resize(num_samples_oob, 0);
    accuracy_normal = computePredictionAccuracyInternal(&prederr_normal_casewise);
  } else {
    accuracy_normal = computePredictionAccuracyInternal(NULL);
  }

  prediction_terminal_nodeIDs.clear();
  prediction_terminal_nodeIDs.resize(num_samples_oob, 0);

  // Reserve space for permutations, initialize with oob_sampleIDs
  std::vector<size_t> permutations(oob_sampleIDs);

  // Randomly permute for all independent variables
  for (size_t i = 0; i < num_independent_variables; ++i) {

    // Check whether the i-th variable is used in the
	  // tree:
    bool isused = false;
    for (size_t j = 0; j < split_varIDs.size(); ++j) {
      if (split_varIDs[j] == i) {
        isused = true;
        break;
      }
    }
     
	 // Only do permutations if the variable is used in the tree, otherwise variable importance is 0
    if (isused) {
      // Permute and compute prediction accuracy again for this permutation and save difference
      permuteAndPredictOobSamples(i, permutations);
      double accuracy_permuted;
      if (importance_mode == IMP_PERM_CASEWISE) {
        accuracy_permuted = computePredictionAccuracyInternal(&prederr_shuf_casewise);
        for (size_t j = 0; j < num_samples_oob; ++j) {
          size_t pos = i * num_samples + oob_sampleIDs[j];
          forest_importance_casewise[pos] += prederr_shuf_casewise[j] - prederr_normal_casewise[j];
        }
      } else {
        accuracy_permuted = computePredictionAccuracyInternal(NULL);
      }
  
      double accuracy_difference = accuracy_normal - accuracy_permuted;
      forest_importance[i] += accuracy_difference;
  
      // Compute variance
      if (importance_mode == IMP_PERM_BREIMAN) {
        forest_variance[i] += accuracy_difference * accuracy_difference;
      } else if (importance_mode == IMP_PERM_LIAW) {
        forest_variance[i] += accuracy_difference * accuracy_difference * num_samples_oob;
      }
    }
  }
}

// #nocov start
void Tree::appendToFile(std::ofstream& file) {

  // Save general fields
  saveVector2D(child_nodeIDs, file);
  saveVector1D(split_varIDs, file);
  saveVector1D(split_values, file);

  // Call special functions for subclasses to save special fields.
  appendToFileInternal(file);
}
// #nocov end

void Tree::createPossibleSplitVarSubset(std::vector<size_t>& result) {

  size_t num_vars = data->getNumCols();

  // For corrected Gini importance add dummy variables
  if (importance_mode == IMP_GINI_CORRECTED) {
    num_vars += data->getNumCols();
  }

  // Randomly add non-deterministic variables (according to weights if needed)
  if (split_select_weights->empty()) {
    if (deterministic_varIDs->empty()) {
      drawWithoutReplacement(result, random_number_generator, num_vars, mtry);
    } else {
      drawWithoutReplacementSkip(result, random_number_generator, num_vars, (*deterministic_varIDs), mtry);
    }
  } else {
    drawWithoutReplacementWeighted(result, random_number_generator, num_vars, mtry, *split_select_weights);
  }

  // Always use deterministic variables
  std::copy(deterministic_varIDs->begin(), deterministic_varIDs->end(), std::inserter(result, result.end()));
}

/* HIERARCHICAL MODE:
Restrict candidate variables to split according to the activation levels present. */
/*In summary: we look at all the observations in the node, collect all the levels,
and collect the variable (IDs) of all the ones in common*/
/* This happens in each node*/
bool Tree::prepareHierarchicalSplit(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {
  std::vector<size_t> node_samples;
  if (splitrule == HIERARCHICAL_PROJECTED) {
    node_samples = projected_node_samples[nodeID];
  } else {
    node_samples.reserve(end_pos[nodeID] - start_pos[nodeID]);
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      node_samples.push_back(sampleIDs[pos]);
    }
  }
  return prepareHierarchicalSplit(node_samples, possible_split_varIDs);
}

bool Tree::prepareHierarchicalSplit(const std::vector<size_t>& node_samples,
    std::vector<size_t>& possible_split_varIDs) {
  /* Reset default configuration for the split*/
  hierarchical_activation_split = false;
  min_node_size = default_min_node_size;
  min_bucket = default_min_bucket;
  max_depth = default_max_depth;
  if (activation_variable_id == std::numeric_limits<size_t>::max()) { /* No activation variable specified, so no hierarchical split is needed */
    return false;
  }
  /*If there is an activation variable, it should be one of the predictors*/
  if (hierarchical_variable_groups == 0 || activation_variable_id >= data->getNumCols()) {
    throw std::runtime_error("Invalid hierarchical variable configuration.");
  }

  /* Extract the activation levels present in the supplied samples. */
  std::set<double> activation_values; /* Set ignores duplicates*/
  for (size_t sampleID : node_samples) {
    double value = data->get_x(sampleID, activation_variable_id); /* Extract the associated activation level */
    if (std::isnan(value) || value < 1 || floor(value) != value) {
      throw std::runtime_error("Activation variable must be a non-missing categorical variable.");
    }
    activation_values.insert(value); /* Collects such activation levels */
  }

  /* If no activation levels are found, no hierarchical split is possible */
  if (activation_values.empty()) {
    return false;
  }

  std::vector<size_t> allowed_variables;
  bool first_level = true;
  for (double activation_value : activation_values) { /* For each activation level*/
    size_t level = static_cast<size_t>(activation_value);
    if (level > hierarchical_variable_groups->size()) {
      throw std::runtime_error("No predictor group was supplied for an activation level.");
    }

    const std::vector<size_t>& group = (*hierarchical_variable_groups)[level - 1]; /*We look at the groups of variables in this level*/
    if (first_level) {
      allowed_variables = group; /*If this level is the first one, we stract its groups of variables first*/
      first_level = false;
    } else if (splitrule == HIERARCHICAL_PROJECTED) {
      for (size_t variableID : group) {
        if (std::find(allowed_variables.begin(), allowed_variables.end(), variableID) ==
            allowed_variables.end()) {
          allowed_variables.push_back(variableID);
        }
      }
    } else { /*Otherwise, if it is not the first one (so we look at another level)*/
      std::vector<size_t> shared_variables; /*New allowed variables, after comparing allowed_variables with the ones in the current group*/
      for (size_t variableID : allowed_variables) { /*For each allowed variable,*/
        if (std::find(group.begin(), group.end(), variableID) != group.end()) { /*check if it belongs to the current group,*/
          shared_variables.push_back(variableID); /*If so, it is still considered as such*/
        }
      }
      allowed_variables.swap(shared_variables); /*Update the vector*/
    }
  }

  /*If there are still activation levels, Z is also considered as a variable to split*/
  if (activation_values.size() > 1) {
    allowed_variables.push_back(activation_variable_id);
  }

  std::vector<size_t> allowed;
  allowed.reserve(allowed_variables.size() * (importance_mode == IMP_GINI_CORRECTED ? 2 : 1));
  for (size_t variableID : allowed_variables) {
    if (variableID >= data->getNumCols()) {
      throw std::runtime_error("Invalid predictor in hierarchical variable group.");
    }
    allowed.push_back(variableID);
    if (importance_mode == IMP_GINI_CORRECTED) {
      allowed.push_back(variableID + data->getNumCols());
    }
  }

  /* Deterministic variables are always considered, while the remaining
     candidates are sampled according to mtry and split-selection weights. */
  /* Mtry changes at each iteration, as sqrt(k), where k is the number of allowed variables.
  This is below*/
  std::vector<size_t> mandatory;
  std::vector<size_t> candidates;
  std::vector<double> candidate_weights;
  for (size_t variableID : allowed) { 
    if (std::find(deterministic_varIDs->begin(), deterministic_varIDs->end(), variableID) !=
        deterministic_varIDs->end()) {
      mandatory.push_back(variableID);
    } else {
      double weight = split_select_weights->empty() ? 1 :
          (*split_select_weights)[variableID];
      if (weight > 0) {
        candidates.push_back(variableID);
        candidate_weights.push_back(weight);
      }
    }
  }

  /*Here we recompute mtry as sqrt(k) when it was not specified otherwise*/
  size_t node_mtry = mtry;
  size_t num_eligible_variables = candidates.size() + mandatory.size();
  if (mtry_was_default && num_eligible_variables > 0) {
    double local_default = std::sqrt(static_cast<double>(num_eligible_variables));
    node_mtry = mtry_default_round_up ? static_cast<size_t>(std::ceil(local_default)) :
        static_cast<size_t>(std::floor(local_default));
    node_mtry = std::max(static_cast<size_t>(1), node_mtry);
  }

  size_t num_random_variables = std::min(node_mtry, candidates.size());
  possible_split_varIDs.clear();
  possible_split_varIDs.insert(possible_split_varIDs.end(), mandatory.begin(), mandatory.end());
  if (num_random_variables > 0) {
    if (split_select_weights->empty()) {
      drawWithoutReplacementFromVector(possible_split_varIDs, candidates, random_number_generator,
          num_random_variables);
    } else {
      std::vector<size_t> selected;
      std::vector<bool> used(candidates.size(), false);
      std::discrete_distribution<size_t> distribution(candidate_weights.begin(), candidate_weights.end());
      for (size_t i = 0; i < num_random_variables; ++i) {
        size_t draw;
        do {
          draw = distribution(random_number_generator);
        } while (used[draw]);
        used[draw] = true;
        selected.push_back(candidates[draw]);
      }
      possible_split_varIDs.insert(possible_split_varIDs.end(), selected.begin(), selected.end());
    }
  }
  return false;
}

bool Tree::isVariableActiveForSample(size_t sampleID, size_t variableID) const {
  if (variableID == activation_variable_id) {
    return true;
  }
  if (activation_variable_id >= data->getNumCols() || hierarchical_variable_groups == 0) {
    throw std::runtime_error("Invalid hierarchical variable configuration.");
  }
  const double activation_value = data->get_x(sampleID, activation_variable_id);
  if (std::isnan(activation_value) || activation_value < 1 ||
      std::floor(activation_value) != activation_value ||
      activation_value > hierarchical_variable_groups->size()) {
    throw std::runtime_error("Activation variable must be a valid non-missing categorical variable.");
  }
  const std::vector<size_t>& group =
      (*hierarchical_variable_groups)[static_cast<size_t>(activation_value) - 1];
  return std::find(group.begin(), group.end(), variableID) != group.end();
}

bool Tree::splitNode(size_t nodeID) {
  
  // Select random subset of variables to possibly split at
  std::vector<size_t> possible_split_varIDs;
  if (activation_variable_id == std::numeric_limits<size_t>::max()) {
    createPossibleSplitVarSubset(possible_split_varIDs);
  }

  bool any_na = data->hasNA();
  nan_go_right = false;
  
  // Call subclass method, sets split_varIDs and split_values
  bool stop = splitNodeInternal(nodeID, possible_split_varIDs);
  if (stop) {
    // Terminal node
    return true;
  }

  size_t split_varID = split_varIDs[nodeID];
  double split_value = split_values[nodeID];

  // Save non-permuted variable for prediction
  split_varIDs[nodeID] = data->getUnpermutedVarID(split_varID);

  // Create child nodes
  size_t left_child_nodeID = split_varIDs.size();
  child_nodeIDs[0][nodeID] = left_child_nodeID;
  createEmptyNode();
  start_pos[left_child_nodeID] = start_pos[nodeID];

  size_t right_child_nodeID = split_varIDs.size();
  child_nodeIDs[1][nodeID] = right_child_nodeID;
  createEmptyNode();
  start_pos[right_child_nodeID] = end_pos[nodeID];

  setLookaheadChildSplits(nodeID, left_child_nodeID, right_child_nodeID);

  if (splitrule == HIERARCHICAL_PROJECTED) {
    setProjectedChildSamples(nodeID, left_child_nodeID, right_child_nodeID);
    start_pos[left_child_nodeID] = end_pos[left_child_nodeID] = 0;
    start_pos[right_child_nodeID] = end_pos[right_child_nodeID] = 0;
    return false;
  }

  // For each sample in node, assign to left or right child
  if (data->isOrderedVariable(split_varID)) {
    // Ordered: left is <= splitval and right is > splitval
    size_t pos = start_pos[nodeID];
    while (pos < start_pos[right_child_nodeID]) {
      size_t sampleID = sampleIDs[pos];
      
      if (any_na && std::isnan(data->get_x(sampleID, split_varID))) {
        if (nan_go_right) {
          // If going to right, move to right end
          --start_pos[right_child_nodeID];
          std::swap(sampleIDs[pos], sampleIDs[start_pos[right_child_nodeID]]);
          child_nodeIDs[2][nodeID] = right_child_nodeID;
        } else {
          // If going to left, do nothing
          ++pos;
          child_nodeIDs[2][nodeID] = left_child_nodeID;
        }
      } else {
        if (data->get_x(sampleID, split_varID) <= split_value) {
          // If going to left, do nothing
          ++pos;
        } else {
          // If going to right, move to right end
          --start_pos[right_child_nodeID];
          std::swap(sampleIDs[pos], sampleIDs[start_pos[right_child_nodeID]]);
        }
      }
    }
  } else {
    // Unordered: If bit at position is 1 -> right, 0 -> left
    size_t pos = start_pos[nodeID];
    while (pos < start_pos[right_child_nodeID]) {
      size_t sampleID = sampleIDs[pos];
      double level = data->get_x(sampleID, split_varID);
      size_t factorID = floor(level) - 1;
      size_t splitID = floor(split_value);

      // Left if 0 found at position factorID
      if (!(splitID & (1ULL << factorID))) {
        // If going to left, do nothing
        ++pos;
      } else {
        // If going to right, move to right end
        --start_pos[right_child_nodeID];
        std::swap(sampleIDs[pos], sampleIDs[start_pos[right_child_nodeID]]);
      }
    }
  }

  // End position of left child is start position of right child
  end_pos[left_child_nodeID] = start_pos[right_child_nodeID];
  end_pos[right_child_nodeID] = end_pos[nodeID];

  // No terminal node
  return false;
}

void Tree::createEmptyNode() {
  split_varIDs.push_back(0);
  split_values.push_back(0);
  child_nodeIDs[0].push_back(0);
  child_nodeIDs[1].push_back(0);
  if (data->hasNA()) {
    child_nodeIDs[2].push_back(0);
  }
  start_pos.push_back(0);
  end_pos.push_back(0);
  projected_node_samples.emplace_back();
  
  if (save_node_stats) {
    num_samples_nodes.push_back(0);
    split_stats.push_back(0);
  }

  createEmptyNodeInternal();
}

size_t Tree::dropDownSamplePermuted(size_t permuted_varID, size_t sampleID, size_t permuted_sampleID) {

  // Start in root and drop down
  size_t nodeID = 0;
  while (child_nodeIDs[0][nodeID] != 0 || child_nodeIDs[1][nodeID] != 0) {

    // Permute if variable is permutation variable
    size_t split_varID = split_varIDs[nodeID];
    size_t sampleID_final = sampleID;
    if (split_varID == permuted_varID) {
      sampleID_final = permuted_sampleID;
    }

    // Move to child
    double value = data->get_x(sampleID_final, split_varID);
    if (data->isOrderedVariable(split_varID)) {
      if (value <= split_values[nodeID]) {
        // Move to left child
        nodeID = child_nodeIDs[0][nodeID];
      } else {
        // Move to right child
        nodeID = child_nodeIDs[1][nodeID];
      }
    } else {
      size_t factorID = floor(value) - 1;
      size_t splitID = floor(split_values[nodeID]);

      // Left if 0 found at position factorID
      if (!(splitID & (1ULL << factorID))) {
        // Move to left child
        nodeID = child_nodeIDs[0][nodeID];
      } else {
        // Move to right child
        nodeID = child_nodeIDs[1][nodeID];
      }
    }

  }
  return nodeID;
}

void Tree::permuteAndPredictOobSamples(size_t permuted_varID, std::vector<size_t>& permutations) {

  // Permute OOB sample
  //std::vector<size_t> permutations(oob_sampleIDs);
  std::shuffle(permutations.begin(), permutations.end(), random_number_generator);

  // For each sample, drop down the tree and add prediction
  for (size_t i = 0; i < num_samples_oob; ++i) {
    size_t nodeID = dropDownSamplePermuted(permuted_varID, oob_sampleIDs[i], permutations[i]);
    prediction_terminal_nodeIDs[i] = nodeID;
  }
}

std::vector<std::vector<double>> Tree::predictProjectedTree(bool hierarchical_projection,
    bool impute_activation_projection) {
  const size_t num_variables = data->getNumCols();
  const double missing_prediction = std::numeric_limits<double>::quiet_NaN();

  if (splitrule == HIERARCHICAL_PROJECTED) {
    std::vector<std::vector<double>> predictions(num_variables,
        std::vector<double>(num_samples, missing_prediction));
    std::map<size_t, size_t> inbag_counts_by_sample;
    for (size_t sampleID : sampleIDs) {
      ++inbag_counts_by_sample[sampleID];
    }
    if (inbag_counts_by_sample.empty()) {
      throw std::runtime_error("Projected importance requires in-bag observations.");
    }

    for (size_t projected_varID = 0; projected_varID < num_variables; ++projected_varID) {
      std::map<std::vector<size_t>, std::vector<size_t>> oob_samples_by_mask;
      for (size_t sampleID : oob_sampleIDs) {
        std::vector<size_t> ignored_variables(1, projected_varID);
        if (hierarchical_projection) {
          for (size_t variableID = 0; variableID < num_variables; ++variableID) {
            if (std::isnan(data->get_x(sampleID, variableID))) {
              ignored_variables.push_back(variableID);
            }
          }
        }
        std::sort(ignored_variables.begin(), ignored_variables.end());
        ignored_variables.erase(std::unique(ignored_variables.begin(), ignored_variables.end()),
            ignored_variables.end());
        oob_samples_by_mask[ignored_variables].push_back(sampleID);
      }

      for (const auto& mask_and_samples : oob_samples_by_mask) {
        const std::vector<size_t>& ignored_variables = mask_and_samples.first;
        typedef std::pair<std::vector<double>, std::vector<size_t>> ProjectedCellSums;
        std::vector<std::map<std::vector<size_t>, ProjectedCellSums>> cells_by_depth;

        auto get_projected_frontiers = [&](size_t sampleID) {
          std::vector<std::vector<size_t>> frontiers;
          std::vector<size_t> current_frontier(1, 0);
          bool has_internal_nodes = true;
          while (has_internal_nodes) {
            std::vector<size_t> next_frontier;
            has_internal_nodes = false;
            for (size_t nodeID : current_frontier) {
              const bool is_terminal = child_nodeIDs[0][nodeID] == 0 &&
                  child_nodeIDs[1][nodeID] == 0;
              if (is_terminal) {
                next_frontier.push_back(nodeID);
                continue;
              }

              has_internal_nodes = true;
              const size_t split_varID = split_varIDs[nodeID];
              if (std::binary_search(ignored_variables.begin(), ignored_variables.end(),
                      split_varID) ||
                  !isVariableActiveForSample(sampleID, split_varID)) {
                next_frontier.push_back(child_nodeIDs[0][nodeID]);
                next_frontier.push_back(child_nodeIDs[1][nodeID]);
              } else {
                next_frontier.push_back(getChildID(sampleID, nodeID, split_varID));
              }
            }
            std::sort(next_frontier.begin(), next_frontier.end());
            next_frontier.erase(std::unique(next_frontier.begin(), next_frontier.end()),
                next_frontier.end());
            frontiers.push_back(next_frontier);
            current_frontier.swap(next_frontier);
          }
          return frontiers;
        };

        for (const auto& sample_and_count : inbag_counts_by_sample) {
          const std::vector<std::vector<size_t>> frontiers =
              get_projected_frontiers(sample_and_count.first);
          for (size_t depth = 0; depth < frontiers.size(); ++depth) {
            if (cells_by_depth.size() <= depth) {
              cells_by_depth.resize(depth + 1);
            }
            ProjectedCellSums& cell = cells_by_depth[depth][frontiers[depth]];
            if (cell.first.empty()) {
              cell.first.resize(hierarchical_variable_groups->size(), 0);
              cell.second.resize(hierarchical_variable_groups->size(), 0);
            }
            const size_t activation_level = static_cast<size_t>(
                std::floor(data->get_x(sample_and_count.first, activation_variable_id))) - 1;
            cell.first[activation_level] +=
                data->get_y(sample_and_count.first, 0) * sample_and_count.second;
            cell.second[activation_level] += sample_and_count.second;
          }
        }

        for (size_t sampleID : mask_and_samples.second) {
          const std::vector<std::vector<size_t>> frontiers =
              get_projected_frontiers(sampleID);
          auto prediction_from_cell = [&](const ProjectedCellSums& cell, bool filter_inactive,
              double& prediction) {
            double response_sum = 0;
            size_t sample_count = 0;
            for (size_t level = 0; level < cell.second.size(); ++level) {
              bool has_required_variable = false;
              if (filter_inactive) {
                for (size_t variableID : ignored_variables) {
                  if (isVariableActiveForSample(sampleID, variableID)) {
                    continue;
                  }
                  const std::vector<size_t>& active_variables =
                      (*hierarchical_variable_groups)[level];
                  if (std::find(active_variables.begin(), active_variables.end(), variableID) !=
                      active_variables.end()) {
                    has_required_variable = true;
                    break;
                  }
                }
              }
              if (!has_required_variable) {
                response_sum += cell.first[level];
                sample_count += cell.second[level];
              }
            }
            if (sample_count == 0) {
              return false;
            }
            prediction = response_sum / static_cast<double>(sample_count);
            return true;
          };
          bool found = false;
          for (size_t depth = frontiers.size(); depth > 0; --depth) {
            const size_t current_depth = depth - 1;
            if (current_depth >= cells_by_depth.size()) {
              continue;
            }
            const auto cell = cells_by_depth[current_depth].find(frontiers[current_depth]);
            if (cell != cells_by_depth[current_depth].end() &&
                prediction_from_cell(cell->second, true, predictions[projected_varID][sampleID])) {
              found = true;
              break;
            }
          }
          if (!found) {
            for (size_t depth = frontiers.size(); depth > 0; --depth) {
              const size_t current_depth = depth - 1;
              if (current_depth >= cells_by_depth.size()) {
                continue;
              }
              const auto cell = cells_by_depth[current_depth].find(frontiers[current_depth]);
              if (cell != cells_by_depth[current_depth].end() &&
                  prediction_from_cell(cell->second, false, predictions[projected_varID][sampleID])) {
                break;
              }
            }
          }
        }
      }
    }
    return predictions;
  }

  std::vector<std::vector<double>> imputed_projection_values;
  if (impute_activation_projection) {
    if (activation_variable_id >= num_variables) {
      throw std::runtime_error("OOB-imputed projected MDA requires an activation variable.");
    }

    bool activation_variable_is_split = false;
    for (size_t nodeID = 0; nodeID < split_varIDs.size(); ++nodeID) {
      if ((child_nodeIDs[0][nodeID] != 0 || child_nodeIDs[1][nodeID] != 0) &&
          split_varIDs[nodeID] == activation_variable_id) {
        activation_variable_is_split = true;
        break;
      }
    }
    if (activation_variable_is_split) {
      imputed_projection_values.assign(num_samples,
          std::vector<double>(num_variables, missing_prediction));
      for (size_t sampleID = 0; sampleID < num_samples; ++sampleID) {
        for (size_t variableID = 0; variableID < num_variables; ++variableID) {
          imputed_projection_values[sampleID][variableID] = data->get_x(sampleID, variableID);
        }
      }

      for (size_t variableID = 0; variableID < num_variables; ++variableID) {
        if (variableID == activation_variable_id) {
          continue;
        }

        std::vector<size_t> donor_sample_ids;
        for (size_t sampleID = 0; sampleID < num_samples; ++sampleID) {
          if (!std::isnan(data->get_x(sampleID, variableID))) {
            donor_sample_ids.push_back(sampleID);
          }
        }
        bool has_missing_values = false;
        for (size_t sampleID = 0; sampleID < num_samples; ++sampleID) {
          if (std::isnan(imputed_projection_values[sampleID][variableID])) {
            has_missing_values = true;
            break;
          }
        }
        if (!has_missing_values) {
          continue;
        }
        if (donor_sample_ids.empty()) {
          throw std::runtime_error("No observed training values are available to impute a predictor.");
        }

        std::uniform_int_distribution<size_t> donor_distribution(0, donor_sample_ids.size() - 1);
        for (size_t sampleID = 0; sampleID < num_samples; ++sampleID) {
          if (std::isnan(imputed_projection_values[sampleID][variableID])) {
            const size_t donor_sampleID = donor_sample_ids[donor_distribution(random_number_generator)];
            imputed_projection_values[sampleID][variableID] =
                data->get_x(donor_sampleID, variableID);
          }
        }
      }
    }
  }

  auto get_projected_child_id = [&](size_t sampleID, size_t nodeID, size_t split_varID,
      bool use_imputed_projection_value) {
    const double value = use_imputed_projection_value ?
        imputed_projection_values[sampleID][split_varID] : data->get_x(sampleID, split_varID);
    if (std::isnan(value)) {
      if (child_nodeIDs.size() > 2 && child_nodeIDs[2][nodeID] != 0) {
        return child_nodeIDs[2][nodeID];
      }
      return child_nodeIDs[0][nodeID];
    }
    if (data->isOrderedVariable(split_varID)) {
      return value <= split_values[nodeID] ? child_nodeIDs[0][nodeID] : child_nodeIDs[1][nodeID];
    }

    const size_t factorID = static_cast<size_t>(std::floor(value)) - 1;
    const size_t splitID = static_cast<size_t>(std::floor(split_values[nodeID]));
    return (splitID & (1ULL << factorID)) ? child_nodeIDs[1][nodeID] : child_nodeIDs[0][nodeID];
  };

  if (hierarchical_projection) {
    typedef std::map<std::vector<size_t>, std::pair<double, size_t>> ProjectedCells;
    std::vector<std::vector<double>> predictions(num_variables,
        std::vector<double>(num_samples, missing_prediction));
    std::map<size_t, size_t> inbag_counts_by_sample;
    for (size_t sampleID : sampleIDs) {
      ++inbag_counts_by_sample[sampleID];
    }
    if (inbag_counts_by_sample.empty()) {
      throw std::runtime_error("Projected importance requires in-bag observations.");
    }

    for (size_t projected_varID = 0; projected_varID < num_variables; ++projected_varID) {
      std::map<std::vector<size_t>, std::vector<size_t>> oob_samples_by_mask;
      for (size_t sampleID : oob_sampleIDs) {
        std::vector<size_t> ignored_variables(1, projected_varID);
        for (size_t variableID = 0; variableID < num_variables; ++variableID) {
          if (std::isnan(data->get_x(sampleID, variableID))) {
            ignored_variables.push_back(variableID);
          }
        }
        std::sort(ignored_variables.begin(), ignored_variables.end());
        ignored_variables.erase(std::unique(ignored_variables.begin(), ignored_variables.end()),
            ignored_variables.end());
        oob_samples_by_mask[ignored_variables].push_back(sampleID);
      }

      for (const auto& mask_and_samples : oob_samples_by_mask) {
        const std::vector<size_t>& ignored_variables = mask_and_samples.first;
        std::vector<ProjectedCells> inbag_cells_by_depth;

        auto get_projected_frontiers = [&](size_t sampleID) {
          std::vector<std::vector<size_t>> frontiers;
          std::vector<size_t> current_frontier(1, 0);
          bool has_internal_nodes = true;
          while (has_internal_nodes) {
            std::vector<size_t> next_frontier;
            has_internal_nodes = false;
            for (size_t nodeID : current_frontier) {
              const bool is_terminal = child_nodeIDs[0][nodeID] == 0 &&
                  child_nodeIDs[1][nodeID] == 0;
              if (is_terminal) {
                next_frontier.push_back(nodeID);
                continue;
              }

              has_internal_nodes = true;
              const size_t split_varID = split_varIDs[nodeID];
              if (std::binary_search(ignored_variables.begin(), ignored_variables.end(),
                  split_varID)) {
                next_frontier.push_back(child_nodeIDs[0][nodeID]);
                next_frontier.push_back(child_nodeIDs[1][nodeID]);
              } else {
                next_frontier.push_back(getChildID(sampleID, nodeID, split_varID));
              }
            }
            std::sort(next_frontier.begin(), next_frontier.end());
            next_frontier.erase(std::unique(next_frontier.begin(), next_frontier.end()),
                next_frontier.end());
            frontiers.push_back(next_frontier);
            current_frontier.swap(next_frontier);
          }
          return frontiers;
        };

        for (const auto& sample_and_count : inbag_counts_by_sample) {
          const std::vector<std::vector<size_t>> frontiers =
              get_projected_frontiers(sample_and_count.first);
          for (size_t depth = 0; depth < frontiers.size(); ++depth) {
            if (inbag_cells_by_depth.size() <= depth) {
              inbag_cells_by_depth.resize(depth + 1);
            }
            std::pair<double, size_t>& cell = inbag_cells_by_depth[depth][frontiers[depth]];
            cell.first += data->get_y(sample_and_count.first, 0) * sample_and_count.second;
            cell.second += sample_and_count.second;
          }
        }

        for (size_t sampleID : mask_and_samples.second) {
          const std::vector<std::vector<size_t>> frontiers = get_projected_frontiers(sampleID);
          for (size_t depth = frontiers.size(); depth > 0; --depth) {
            const size_t current_depth = depth - 1;
            if (current_depth >= inbag_cells_by_depth.size()) {
              continue;
            }
            const auto cell = inbag_cells_by_depth[current_depth].find(frontiers[current_depth]);
            if (cell != inbag_cells_by_depth[current_depth].end() && cell->second.second > 0) {
              predictions[projected_varID][sampleID] =
                  cell->second.first / static_cast<double>(cell->second.second);
              break;
            }
          }
        }
      }
    }
    return predictions;
  }

  typedef std::map<std::vector<size_t>, std::vector<size_t>> ProjectedPartitions;
  std::vector<std::vector<double>> predictions(num_variables,
      std::vector<double>(num_samples, missing_prediction));
  std::vector<ProjectedPartitions> inbag_partitions(num_variables);
  std::vector<ProjectedPartitions> oob_partitions(num_variables);
  std::map<size_t, size_t> inbag_multiplicity;
  std::vector<size_t> unique_inbag_sample_ids;

  for (size_t sampleID : sampleIDs) {
    std::pair<std::map<size_t, size_t>::iterator, bool> inserted =
        inbag_multiplicity.insert(std::make_pair(sampleID, 1));
    if (!inserted.second) {
      ++inserted.first->second;
    } else {
      unique_inbag_sample_ids.push_back(sampleID);
    }
  }
  if (unique_inbag_sample_ids.empty()) {
    throw std::runtime_error("Projected importance requires in-bag observations.");
  }

  for (size_t set = 0; set < 2; ++set) {
    const bool is_inbag = set == 0;
    const std::vector<size_t>& sample_ids = is_inbag ? unique_inbag_sample_ids : oob_sampleIDs;

    for (size_t sampleID : sample_ids) {
      std::vector<size_t> split_variables;
      size_t original_node = 0;
      while (child_nodeIDs[0][original_node] != 0 || child_nodeIDs[1][original_node] != 0) {
        const size_t projected_varID = split_varIDs[original_node];
        const size_t original_child = getChildID(sampleID, original_node, projected_varID);

        if (std::find(split_variables.begin(), split_variables.end(), projected_varID) ==
            split_variables.end()) {
          split_variables.push_back(projected_varID);
          std::vector<size_t> frontier(1, original_node);
          std::vector<size_t> terminal_nodes;
          std::vector<size_t> previous_partition = frontier;
          bool continue_projecting = true;

          while (continue_projecting) {
            std::vector<size_t> next_frontier;
            for (size_t nodeID : frontier) {
              const bool is_terminal = child_nodeIDs[0][nodeID] == 0 &&
                  child_nodeIDs[1][nodeID] == 0;
              if (is_terminal) {
                terminal_nodes.push_back(nodeID);
              } else if (split_varIDs[nodeID] == projected_varID) {
                next_frontier.push_back(child_nodeIDs[0][nodeID]);
                next_frontier.push_back(child_nodeIDs[1][nodeID]);
              } else {
                const bool use_imputed_projection_value = !imputed_projection_values.empty() &&
                    projected_varID == activation_variable_id;
                next_frontier.push_back(get_projected_child_id(
                    sampleID, nodeID, split_varIDs[nodeID], use_imputed_projection_value));
              }
            }

            std::vector<size_t> partition = terminal_nodes;
            partition.insert(partition.end(), next_frontier.begin(), next_frontier.end());
            if (is_inbag) {
              if (!next_frontier.empty() || frontier == std::vector<size_t>(1, 0)) {
                inbag_partitions[projected_varID][partition].push_back(sampleID);
              }
              frontier.swap(next_frontier);
              continue_projecting = !frontier.empty();
            } else {
              const auto matching_partition = inbag_partitions[projected_varID].find(partition);
              if (matching_partition == inbag_partitions[projected_varID].end() ||
                  next_frontier.empty()) {
                oob_partitions[projected_varID][previous_partition].push_back(sampleID);
                continue_projecting = false;
              } else {
                previous_partition.swap(partition);
                frontier.swap(next_frontier);
              }
            }
          }
        }

        original_node = original_child;
      }

      if (!is_inbag) {
        for (size_t variableID = 0; variableID < num_variables; ++variableID) {
          if (std::find(split_variables.begin(), split_variables.end(), variableID) ==
              split_variables.end()) {
            predictions[variableID][sampleID] = split_values[original_node];
          }
        }
      }
    }
  }

  for (size_t variableID = 0; variableID < num_variables; ++variableID) {
    for (const auto& partition_and_rows : oob_partitions[variableID]) {
      const auto inbag_partition = inbag_partitions[variableID].find(partition_and_rows.first);
      if (inbag_partition == inbag_partitions[variableID].end()) {
        throw std::runtime_error("No in-bag observations for a projected OOB region.");
      }

      double response_sum = 0;
      size_t sample_count = 0;
      for (size_t sampleID : inbag_partition->second) {
        const size_t multiplicity = inbag_multiplicity.at(sampleID);
        response_sum += data->get_y(sampleID, 0) * multiplicity;
        sample_count += multiplicity;
      }
      if (sample_count == 0) {
        throw std::runtime_error("No in-bag observations for a projected OOB region.");
      }

      const double response = response_sum / static_cast<double>(sample_count);
      for (size_t sampleID : partition_and_rows.second) {
        predictions[variableID][sampleID] = response;
      }
    }
  }

  return predictions;
}

size_t Tree::getChildID(size_t sampleID, size_t nodeID, size_t split_varID) const {
  const double value = data->get_x(sampleID, split_varID);
  if (std::isnan(value)) {
    if (child_nodeIDs.size() > 2 && child_nodeIDs[2][nodeID] != 0) {
      return child_nodeIDs[2][nodeID];
    }
    return child_nodeIDs[0][nodeID];
  }
  if (data->isOrderedVariable(split_varID)) {
    return value <= split_values[nodeID] ? child_nodeIDs[0][nodeID] : child_nodeIDs[1][nodeID];
  }

  const size_t factorID = static_cast<size_t>(std::floor(value)) - 1;
  const size_t splitID = static_cast<size_t>(std::floor(split_values[nodeID]));
  return (splitID & (1ULL << factorID)) ? child_nodeIDs[1][nodeID] : child_nodeIDs[0][nodeID];
}

void Tree::bootstrap() {

  // Use fraction (default 63.21%) of the samples
  size_t num_samples_inbag = (size_t) num_samples * (*sample_fraction)[0];

  // Reserve space, reserve a little more to be save)
  sampleIDs.reserve(num_samples_inbag);
  oob_sampleIDs.reserve(num_samples * (exp(-(*sample_fraction)[0]) + 0.1));

  std::uniform_int_distribution<size_t> unif_dist(0, num_samples - 1);

  // Start with all samples OOB
  inbag_counts.resize(num_samples, 0);

  // Draw num_samples samples with replacement (num_samples_inbag out of n) as inbag and mark as not OOB
  for (size_t s = 0; s < num_samples_inbag; ++s) {
    size_t draw = unif_dist(random_number_generator);
    sampleIDs.push_back(draw);
    ++inbag_counts[draw];
  }

  // Save OOB samples
  for (size_t s = 0; s < inbag_counts.size(); ++s) {
    if (inbag_counts[s] == 0) {
      oob_sampleIDs.push_back(s);
    }
  }
  num_samples_oob = oob_sampleIDs.size();

  if (!keep_inbag) {
    inbag_counts.clear();
    inbag_counts.shrink_to_fit();
  }
}

void Tree::bootstrapWeighted() {

  // Use fraction (default 63.21%) of the samples
  size_t num_samples_inbag = (size_t) num_samples * (*sample_fraction)[0];

  // Reserve space, reserve a little more to be save)
  sampleIDs.reserve(num_samples_inbag);
  oob_sampleIDs.reserve(num_samples * (exp(-(*sample_fraction)[0]) + 0.1));
  
  std::discrete_distribution<> weighted_dist(case_weights->begin(), case_weights->end());

  // Start with all samples OOB
  inbag_counts.resize(num_samples, 0);
  
  // Draw num_samples samples with replacement (n out of n) as inbag and mark as not OOB
  for (size_t s = 0; s < num_samples_inbag; ++s) {
    size_t draw = weighted_dist(random_number_generator);
    sampleIDs.push_back(draw);
    ++inbag_counts[draw];
  }
  
  // Save OOB samples. In holdout mode these are the cases with 0 weight.
  if (holdout) {
    for (size_t s = 0; s < (*case_weights).size(); ++s) {
      if ((*case_weights)[s] == 0) {
        oob_sampleIDs.push_back(s);
      }
    }
  } else {
    for (size_t s = 0; s < inbag_counts.size(); ++s) {
      if (inbag_counts[s] == 0) {
        oob_sampleIDs.push_back(s);
      }
    }
  }
  num_samples_oob = oob_sampleIDs.size();

  if (!keep_inbag) {
    inbag_counts.clear();
    inbag_counts.shrink_to_fit();
  }
}

void Tree::bootstrapWithoutReplacement() {

  // Use fraction (default 63.21%) of the samples
  size_t num_samples_inbag = (size_t) num_samples * (*sample_fraction)[0];
  shuffleAndSplit(sampleIDs, oob_sampleIDs, num_samples, num_samples_inbag, random_number_generator);
  num_samples_oob = oob_sampleIDs.size();

  if (keep_inbag) {
    // All observation are 0 or 1 times inbag
    inbag_counts.resize(num_samples, 1);
    for (size_t i = 0; i < oob_sampleIDs.size(); i++) {
      inbag_counts[oob_sampleIDs[i]] = 0;
    }
  }
}

void Tree::bootstrapWithoutReplacementWeighted() {

  // Use fraction (default 63.21%) of the samples
  size_t num_samples_inbag = (size_t) num_samples * (*sample_fraction)[0];
  drawWithoutReplacementWeighted(sampleIDs, random_number_generator, num_samples - 1, num_samples_inbag, *case_weights);

  // All observation are 0 or 1 times inbag
  inbag_counts.resize(num_samples, 0);
  for (auto& sampleID : sampleIDs) {
    inbag_counts[sampleID] = 1;
  }

  // Save OOB samples. In holdout mode these are the cases with 0 weight.
  if (holdout) {
    for (size_t s = 0; s < (*case_weights).size(); ++s) {
      if ((*case_weights)[s] == 0) {
        oob_sampleIDs.push_back(s);
      }
    }
  } else {
    for (size_t s = 0; s < inbag_counts.size(); ++s) {
      if (inbag_counts[s] == 0) {
        oob_sampleIDs.push_back(s);
      }
    }
  }
  num_samples_oob = oob_sampleIDs.size();

  if (!keep_inbag) {
    inbag_counts.clear();
    inbag_counts.shrink_to_fit();
  }
}

void Tree::bootstrapClassWise() {
  // Empty on purpose (virtual function only implemented in classification and probability)
}

void Tree::bootstrapWithoutReplacementClassWise() {
  // Empty on purpose (virtual function only implemented in classification and probability)
}

void Tree::setManualInbag() {
  // Select observation as specified in manual_inbag vector
  sampleIDs.reserve(manual_inbag->size());
  inbag_counts.resize(num_samples, 0);
  for (size_t i = 0; i < manual_inbag->size(); ++i) {
    size_t inbag_count = (*manual_inbag)[i];
    if ((*manual_inbag)[i] > 0) {
      for (size_t j = 0; j < inbag_count; ++j) {
        sampleIDs.push_back(i);
      }
      inbag_counts[i] = inbag_count;
    } else {
      oob_sampleIDs.push_back(i);
    }
  }
  num_samples_oob = oob_sampleIDs.size();

  // Shuffle samples
  std::shuffle(sampleIDs.begin(), sampleIDs.end(), random_number_generator);

  if (!keep_inbag) {
    inbag_counts.clear();
    inbag_counts.shrink_to_fit();
  }
}

} // namespace ranger
