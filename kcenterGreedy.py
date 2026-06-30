
# Copyright 2017 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Returns points that minimizes the maximum distance of any point to a center.
Implements the k-Center-Greedy method in
Ozan Sener and Silvio Savarese.  A Geometric Approach to Active Learning for
Convolutional Neural Networks. https://arxiv.org/abs/1708.00489 2017
Distance metric defaults to l2 distance.  Features used to calculate distance
are either raw features or if a model has transform method then uses the output
of model.transform(X).
Can be extended to a robust k centers algorithm that ignores a certain number of
outlier datapoints.  Resulting centers are solution to multiple integer program.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
from sklearn.metrics import pairwise_distances
from scipy.spatial import distance

import abc
import torch

from torch_geometric.utils import to_dense_adj
import networkx as nx

# import kmedoids
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans

class SamplingMethod(object):
  __metaclass__ = abc.ABCMeta

  @abc.abstractmethod
  def __init__(self, X, y, seed, **kwargs):
    self.X = X
    self.y = y
    self.seed = seed

  def flatten_X(self):
    shape = self.X.shape
    flat_X = self.X
    if len(shape) > 2:
      flat_X = np.reshape(self.X, (shape[0],np.product(shape[1:])))
    return flat_X


  @abc.abstractmethod
  def select_batch_(self):
    return

  def select_batch(self, **kwargs):
    return self.select_batch_(**kwargs)

  def select_batch_unc_(self, **kwargs):
      return self.select_batch_unc_(**kwargs)

  def to_dict(self):
    return None



class kCenterGreedy(SamplingMethod):

    def __init__(self, X, unlabeled_set, metric='euclidean'):
        self.X = X
        # self.y = y
        self.flat_X = self.flatten_X()
        self.name = 'kcenter'
        self.features = self.flat_X
        self.unlabeled_set = unlabeled_set
        self.metric = metric
        self.min_distances = None
        self.max_distances = None
        self.n_obs = self.X.shape[0]
        self.already_selected = []

    def update_distances(self, cluster_centers, only_new=True, reset_dist=False):
        """Update min distances given cluster centers.
        Args:
          cluster_centers: indices of cluster centers
          only_new: only calculate distance for newly selected points and update
            min_distances.
          rest_dist: whether to reset min_distances.
        """

        if reset_dist:
          self.min_distances = None
        if only_new:
          cluster_centers = [d for d in cluster_centers
                            if d not in self.already_selected]
        if cluster_centers:
          if len(cluster_centers) > 1:
              x = self.features[cluster_centers]
          else: x = self.features[self.unlabeled_set][cluster_centers]
          # Update min_distances for all examples given new cluster center.
          dist = pairwise_distances(self.features[self.unlabeled_set], x, metric=self.metric)#,n_jobs=4)

          if self.min_distances is None:
            self.min_distances = np.min(dist, axis=1).reshape(-1,1)
          else:
            self.min_distances = np.minimum(self.min_distances, dist)
          
  
    def shortest_path_distance(self, edge_index, num_nodes, unlabeled_set, cluster_centers):
      num_unlabeled = len(unlabeled_set)
      num_labeled = len(cluster_centers)
      dist_path = np.zeros((num_unlabeled, num_labeled))
      # adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)
      G = nx.Graph() 
      elist = edge_index.transpose(0,1).cpu().numpy()
      G.add_edges_from(elist)
      # adj = torch.squeeze(adj)
      for i in range(num_unlabeled):
        for j in range(num_labeled):
          try:
            dist_path[i, j] = nx.shortest_path_length(G, unlabeled_set[i], cluster_centers[j], method='dijkstra')
          except:
            dist_path[i, j] = 1000
            continue  
          
      return dist_path

    def update_path_distances(self, data, cluster_centers, only_new=True, reset_dist=False):
        """Update min distances given cluster centers.
        Args:
          cluster_centers: indices of cluster centers
          only_new: only calculate distance for newly selected points and update
            min_distances.
          rest_dist: whether to reset min_distances.
        """

        if reset_dist:
          self.min_distances = None
        if only_new:
          cluster_centers = [d for d in cluster_centers
                            if d not in self.already_selected]
        if cluster_centers:
          if len(cluster_centers) > 1:
              x = self.features[cluster_centers]
          else: x = self.features[self.unlabeled_set][cluster_centers]
          # Update min_distances for all examples given new cluster center.
          dist = pairwise_distances(self.features[self.unlabeled_set], x, metric=self.metric)#,n_jobs=4)
          dist_path = self.shortest_path_distance(data.edge_index, data.num_nodes, self.unlabeled_set, cluster_centers)

          if self.min_distances is None:
            self.min_fts_distances = np.min(dist, axis=1).reshape(-1,1)
            self.min_path_distances = np.min(dist_path, axis=1).reshape(-1,1)
          else:
            self.min_fts_distances = np.minimum(self.min_fts_distances, dist)
            self.min_path_distances = np.minimum(self.min_path_distances, dist_path)
          self.min_path_distances[np.where(self.min_path_distances==1000)[0]] = 0
          self.min_distances = self.min_fts_distances * self.min_path_distances
          #self.min_distances = self.min_fts_distances
    def select_batch_(self, data, already_selected, N, final_num_per_class, pre_labels, class_balance, **kwargs):
        """
        Diversity promoting active learning method that greedily forms a batch
        to minimize the maximum distance to a cluster center among all unlabeled
        datapoints.
        Args:
          model: model with scikit-like API with decision_function implemented
          already_selected: index of datapoints already selected
          N: batch size
        Returns:
          indices of points selected to minimize distance to cluster centers
        """

        try:
          # Assumes that the transform function takes in original data and not
          # flattened data.
          print('Getting transformed features...')
        #   self.features = model.transform(self.X)
          print('Calculating distances...')
          self.update_distances(already_selected, only_new=False, reset_dist=True)
        except:
          print('Using flat_X as features.')
          self.update_distances(already_selected, only_new=True, reset_dist=False)

        new_batch = []
        num_per_class = []
        labels = data.y[data.labeled_set]
        # for i in range(data.num_classes):
        #   num_per_class.append((labels==i).sum())
        # total_num = sum(num_per_class)
        for _ in range(N):
          for i in range(data.num_classes):
            num_per_class.append((labels==i).sum())
          total_num = sum(num_per_class)          
          if self.already_selected is None:
            # Initialize centers with a randomly selected datapoint
            ind = np.random.choice(np.arange(self.n_obs))
          else:
            min_distances = self.min_distances
            ind = np.argmax(min_distances)
            #ind = np.argmax(self.min_distances)
            
            # balance classes
            while sum(num_per_class) <= total_num:
              if np.argmax(min_distances) > 0:
                if num_per_class[pre_labels[self.unlabeled_set[ind]]] >= final_num_per_class:
                  min_distances[ind] = 0
                  ind = np.argmax(min_distances)
                else:
                  num_per_class[pre_labels[self.unlabeled_set[ind]]] += 1  
              else:
                ind =np.random.choice(np.arange(len(self.unlabeled_set)))    
                num_per_class[pre_labels[self.unlabeled_set[ind]]] += 1      
          # New examples should not be in already selected since those points
          # should have min_distance of zero to a cluster center.
          assert self.unlabeled_set[ind] not in already_selected

          self.update_distances([ind], only_new=True, reset_dist=False)
          new_batch.append(ind)
        print('Maximum distance from cluster centers is %0.2f'
                % max(self.min_distances))


        self.already_selected = already_selected

        return new_batch

    def select_shortest_path(self, data, already_selected, N, final_num_per_class, pre_labels, **kwargs):
        """
        Diversity promoting active learning method that greedily forms a batch
        to minimize the maximum distance to a cluster center among all unlabeled
        datapoints.
        Args:
          model: model with scikit-like API with decision_function implemented
          already_selected: index of datapoints already selected
          N: batch size
        Returns:
          indices of points selected to minimize distance to cluster centers
        """

        try:
          # Assumes that the transform function takes in original data and not
          # flattened data.
          print('Getting transformed features...')
        #   self.features = model.transform(self.X)
          print('Calculating path distances...')
          self.update_path_distances(data, already_selected, only_new=False, reset_dist=True)
        except:
          print('Using flat_X as features.')
          self.update_path_distances(data, already_selected, only_new=True, reset_dist=False)

        new_batch = []
        # num_per_class = []
        # labels = data.y[data.labeled_set]
        # for i in range(data.num_classes):
        #   num_per_class.append((labels==i).sum())
        # total_num = sum(num_per_class)
        for _ in range(N):          
          if self.already_selected is None:
            # Initialize centers with a randomly selected datapoint
            ind = np.random.choice(np.arange(self.n_obs))
          else:
            # min_distances = self.min_distances
            #ind = np.argmax(min_distances)
            ind = np.argmax(self.min_distances)
            
            # balance classes
            # while sum(num_per_class) <= total_num:
            #   if num_per_class[pre_labels[self.unlabeled_set[ind]]] >= final_num_per_class:
            #     min_distances[ind] = 0
            #     ind = np.argmax(min_distances)
            #   else:
            #     num_per_class[pre_labels[self.unlabeled_set[ind]]] += 1
          # New examples should not be in already selected since those points
          # should have min_distance of zero to a cluster center.
          assert self.unlabeled_set[ind] not in already_selected
          

          self.update_path_distances(data, [ind], only_new=True, reset_dist=False)
          new_batch.append(ind)
          #total_num = sum(num_per_class) 
        print('Maximum distance from cluster centers is %0.2f'
                % max(self.min_path_distances))


        self.already_selected = already_selected

        return new_batch

    def select_batch(self, data, already_selected, N, final_num_per_class, pre_labels, **kwargs):
        """
        Diversity promoting active learning method that greedily forms a batch
        to minimize the maximum distance to a cluster center among all unlabeled
        datapoints.
        Args:
          model: model with scikit-like API with decision_function implemented
          already_selected: index of datapoints already selected
          N: batch size
        Returns:
          indices of points selected to minimize distance to cluster centers
        """
        x = self.features[self.unlabeled_set]
        diss = euclidean_distances(x)               
        new_batch = kmedoids.fasterpam(diss, N.cpu().item()).medoids 


        return new_batch

    def select_batch_unbalance(self, data, already_selected, N, final_num_per_class, pre_labels, class_balance, **kwargs):
        """
        Diversity promoting active learning method that greedily forms a batch
        to minimize the maximum distance to a cluster center among all unlabeled
        datapoints.
        Args:
          model: model with scikit-like API with decision_function implemented
          already_selected: index of datapoints already selected
          N: batch size
        Returns:
          indices of points selected to minimize distance to cluster centers
        """

        try:
          # Assumes that the transform function takes in original data and not
          # flattened data.
          print('Getting transformed features...')
        #   self.features = model.transform(self.X)
          print('Calculating distances...')
          self.update_distances(already_selected, only_new=False, reset_dist=True)
        except:
          print('Using flat_X as features.')
          self.update_distances(already_selected, only_new=True, reset_dist=False)

        new_batch = []
        
        for _ in range(N):

          if self.already_selected is None:
            # Initialize centers with a randomly selected datapoint
            ind = np.random.choice(np.arange(self.n_obs))
          else:
            ind = np.argmax(self.min_distances)
            
          # New examples should not be in already selected since those points
          # should have min_distance of zero to a cluster center.
          assert self.unlabeled_set[ind] not in already_selected

          self.update_distances([ind], only_new=True, reset_dist=False)
          new_batch.append(ind)
        print('Maximum distance from cluster centers is %0.2f'
                % max(self.min_distances))


        self.already_selected = already_selected

        return new_batch

