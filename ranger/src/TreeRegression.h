/*-------------------------------------------------------------------------------
 This file is part of ranger.

 Copyright (c) [2014-2018] [Marvin N. Wright]

 This software may be modified and distributed under the terms of the MIT license.

 Please note that the C++ core of ranger is distributed under MIT license and the
 R package "ranger" under GPL3 license.
 #-------------------------------------------------------------------------------*/

#ifndef TREEREGRESSION_H_
#define TREEREGRESSION_H_

#include <vector>
#include <functional>
#include <map>

#include "globals.h"
#include "Tree.h"

namespace ranger {

class TreeRegression: public Tree {
public:
  TreeRegression() = default;

  // Create from loaded forest
  TreeRegression(std::vector<std::vector<size_t>>& child_nodeIDs, std::vector<size_t>& split_varIDs,
      std::vector<double>& split_values);

  TreeRegression(const TreeRegression&) = delete;
  TreeRegression& operator=(const TreeRegression&) = delete;

  virtual ~TreeRegression() override = default;

  void allocateMemory() override;
  void predict(const Data* prediction_data, bool oob_prediction) override;
  void finalizeTree() override;

  double estimate(size_t nodeID);
  void computePermutationImportanceInternal(std::vector<std::vector<size_t>>* permutations);
  void appendToFileInternal(std::ofstream& file) override;

  double getPrediction(size_t sampleID) const {
    if (splitrule == HIERARCHICAL_PROJECTED) {
      return projected_prediction_values[sampleID];
    }
    size_t terminal_nodeID = prediction_terminal_nodeIDs[sampleID];
    return (split_values[terminal_nodeID]);
  }

  size_t getPredictionTerminalNodeID(size_t sampleID) const {
    return prediction_terminal_nodeIDs[sampleID];
  }

  bool getProjectedPredictionFallback(size_t sampleID) const {
    return projected_prediction_fallbacks[sampleID];
  }

  struct ProjectedCell {
    size_t depth;
    std::vector<size_t> frontier;
    std::vector<double> response_sums_by_activation;
    std::vector<size_t> sample_counts_by_activation;
  };

  const std::vector<ProjectedCell>& getProjectedPredictionCells() const {
    return projected_prediction_cells;
  }
  void setProjectedPredictionCells(const std::vector<ProjectedCell>& cells);
  void setProjectedPredictionConfiguration(size_t activation_variable_id,
      const std::vector<std::vector<size_t>>* hierarchical_variable_groups) {
    this->activation_variable_id = activation_variable_id;
    this->hierarchical_variable_groups = hierarchical_variable_groups;
    splitrule = HIERARCHICAL_PROJECTED;
  }

private:
  void indexProjectedPredictionCells();
  const ProjectedCell* findProjectedPredictionCell(size_t depth,
      const std::vector<size_t>& frontier) const;

  struct SplitCandidate {
    bool valid = false;
    size_t varID = 0;
    double value = 0;
    double score = -1;
    double decrease = 0;
    bool nan_go_right = false;
    std::vector<size_t> left_samples;
    std::vector<size_t> right_samples;
  };

  struct PlannedSplit {
    size_t varID;
    double value;
    double score;
    bool nan_go_right;
  };

  bool splitNodeInternal(size_t nodeID, std::vector<size_t>& possible_split_varIDs) override;
  void setLookaheadChildSplits(size_t parent_nodeID, size_t left_nodeID,
      size_t right_nodeID) override;
  void setProjectedChildSamples(size_t parent_nodeID, size_t left_nodeID,
      size_t right_nodeID) override;
  void createEmptyNodeInternal() override;

  double computePredictionAccuracyInternal(std::vector<double>* prediction_error_casewise) override;
  
  // Called by splitNodeInternal(). Sets split_varIDs and split_values.
  bool findBestSplit(size_t nodeID, std::vector<size_t>& possible_split_varIDs);
  bool findBestSplitLookahead(size_t nodeID, const std::vector<size_t>& possible_split_varIDs,
      size_t& best_varID, double& best_value, double& best_decrease);
  bool findBestSplitForSamples(const std::vector<size_t>& samples,
      const std::vector<size_t>& possible_split_varIDs, size_t min_bucket, SplitCandidate& best);
  bool findBestProjectedSplit(size_t nodeID,
      const std::vector<size_t>& possible_split_varIDs);
  void enumerateProjectedSplits(const std::vector<size_t>& samples, size_t varID,
      size_t min_bucket, const std::function<void(const SplitCandidate&)>& evaluate);
  std::vector<std::vector<size_t>> getProjectedFrontiers(size_t sampleID,
      const Data* prediction_data, std::vector<size_t>* inactive_split_varIDs = 0,
      std::vector<size_t>* first_projected_parent = 0,
      size_t* first_projected_parent_depth = 0) const;
  void buildProjectedPredictionCells();
  void enumerateSplits(const std::vector<size_t>& samples, size_t varID, size_t min_bucket,
      const std::function<void(const SplitCandidate&)>& evaluate);
  bool hasMultipleActivationLevels(const std::vector<size_t>& samples) const;
  void findBestSplitValueSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease);
  void findBestSplitValueSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
      std::vector<double>& sums, std::vector<size_t>& counter);
  void findBestSplitValueLargeQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease);
  void findBestSplitValueUnordered(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease);

  bool findBestSplitMaxstat(size_t nodeID, std::vector<size_t>& possible_split_varIDs);

  bool findBestSplitExtraTrees(size_t nodeID, std::vector<size_t>& possible_split_varIDs);
  void findBestSplitValueExtraTrees(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease);
  void findBestSplitValueExtraTrees(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
      std::vector<double>& sums_right, std::vector<size_t>& n_right);
  void findBestSplitValueExtraTreesUnordered(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease);

  bool findBestSplitBeta(size_t nodeID, std::vector<size_t>& possible_split_varIDs);
  void findBestSplitValueBeta(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node, double& best_value,
      size_t& best_varID, double& best_decrease);
  void findBestSplitValueBeta(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node, double& best_value,
      size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
      std::vector<double>& sums_right, std::vector<size_t>& n_right);
  
  bool findBestSplitPoisson(size_t nodeID, std::vector<size_t>& possible_split_varIDs);
  void findBestSplitValuePoissonSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease);
  void findBestSplitValuePoissonSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
      double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
      std::vector<double>& sums, std::vector<size_t>& counter);

  void findBestSplitValueNanSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                   double& best_value, size_t& best_varID, double& best_decrease);
  void findBestSplitValueNanSmallQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                   double& best_value, size_t& best_varID, double& best_decrease, std::vector<double> possible_split_values,
                                   std::vector<double>& sums, std::vector<size_t>& counter);
  void findBestSplitValueNanLargeQ(size_t nodeID, size_t varID, double sum_node, size_t num_samples_node,
                                   double& best_value, size_t& best_varID, double& best_decrease);

  void addImpurityImportance(size_t nodeID, size_t varID, double decrease);

  double computePredictionMSE();
  
  // Compute sum of responses in node. As in-class definition, this is inline by default.
  double sumNodeResponse(size_t nodeID) {
    double sum_node = 0;
    if (splitrule == HIERARCHICAL_PROJECTED) {
      for (size_t sampleID : projected_node_samples[nodeID]) {
        sum_node += data->get_y(sampleID, 0);
      }
      return sum_node;
    }
    for (size_t pos = start_pos[nodeID]; pos < end_pos[nodeID]; ++pos) {
      sum_node += data->get_y(sampleIDs[pos], 0);
    }
    return sum_node;
  }

  void cleanUpInternal() override {
    counter.clear();
    counter.shrink_to_fit();
    sums.clear();
    sums.shrink_to_fit();
  }

  std::vector<size_t> counter;
  std::vector<double> sums;
  bool lookahead_children_pending = false;
  std::vector<bool> lookahead_allowed;
  PlannedSplit pending_left_split;
  PlannedSplit pending_right_split;
  std::map<size_t, PlannedSplit> planned_splits;
  std::vector<ProjectedCell> projected_prediction_cells;
  std::map<std::pair<size_t, std::vector<size_t>>, size_t> projected_prediction_cell_lookup;
  std::vector<double> projected_prediction_values;
  std::vector<bool> projected_prediction_fallbacks;
};

} // namespace ranger

#endif /* TREEREGRESSION_H_ */
