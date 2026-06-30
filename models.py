import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from torch_geometric.data import Data
from torch_geometric.typing import Adj, OptTensor, PairTensor, Size
from typing import Optional, Tuple, Union
from torch import Tensor
import math

# from gnn_node import GNN_node_TU

from torch_geometric.nn import (ChebConv, GCNConv, SGConv, GINConv, ResGatedGraphConv,
                                GATConv, GATv2Conv, SuperGATConv,
                                APPNP, GCN2Conv,
                                MLP, JumpingKnowledge, MessagePassing,
                                FAConv, SAGEConv)

from torch_geometric.utils import to_scipy_sparse_matrix
from torch_geometric.utils import softmax, k_hop_subgraph, to_undirected, add_self_loops
from torch_geometric.nn.conv.gcn_conv import gcn_norm
import torch_sparse
from torch_sparse import SparseTensor, matmul
import scipy.sparse
import numpy as np
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_scatter import gather_csr, scatter, segment_csr
from torch_geometric.utils import (
    is_sparse,
    is_torch_sparse_tensor,
    to_edge_index,
)

from torch_geometric.utils.num_nodes import maybe_num_nodes

class GCNNet(torch.nn.Module):
    def __init__(self, dataset, args):
        super(GCNNet, self).__init__()

        self.args = args
        self.conv1 = GCNConv(dataset.num_features,
                             args.hidden_dim,
                             cached= True,
                             add_self_loops = True,
                             normalize = True)
        self.conv2 = GCNConv(args.hidden_dim,
                            dataset.num_classes,
                            cached= True,
                            add_self_loops = True,
                            normalize = True)


    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, None
        
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        return x #F.log_softmax(x, dim=1)
    
class GATNet(torch.nn.Module):
    def __init__(self, dataset, args):
        super(GATNet, self).__init__()

        self.args = args
        self.conv1 = GATConv(dataset.num_features, args.hidden_dim, heads=8)
        self.conv2 = GATConv(args.hidden_dim * 8, dataset.num_classes, heads=1, concat=False, dropout=0.6)


    def forward(self, data):

        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        return x #x.log_softmax(dim=-1)

class GraphSAGE(torch.nn.Module):
    def __init__(self, dataset, args):
        super(GraphSAGE, self).__init__()

        self.args = args
        self.conv1 = SAGEConv(dataset.num_features, args.hidden_dim)
        self.conv2 = SAGEConv(args.hidden_dim, dataset.num_classes)

    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x #F.log_softmax(x, dim=1)
    
class SGCNet(torch.nn.Module):
    def __init__(self, dataset, args):
        super().__init__()

        self.args = args
        self.conv1 = SGConv(dataset.num_features, dataset.num_classes, K=2,
                            cached=True)

    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = self.conv1(x, edge_index, edge_weight= edge_weight)
        return x #F.log_softmax(x, dim=1)


class APPNPNet(torch.nn.Module):
    def __init__(self, dataset, args):
        super().__init__()
        self.args = args
        self.lin1 = nn.Linear(dataset.num_features, args.hidden_dim)
        self.lin2 = nn.Linear(args.hidden_dim, dataset.num_classes)
        self.prop1 = APPNP(10, 0.1)

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()

    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = F.relu(self.lin1(x))
        x = F.dropout(x, training=self.training)
        x = self.lin2(x)
        x = self.prop1(x, edge_index, edge_weight=edge_weight)
        return x #F.log_softmax(x, dim=1)

class MLPReadout(nn.Module):
    """Implements MLP Readout."""

    def __init__(self, input_dim, output_dim, L=2):  # L=nb_hidden_layers
        super().__init__()
        list_FC_layers = [nn.Linear(input_dim // 2 ** l, input_dim // 2 ** (l + 1), bias=True) for l in range(L)]
        list_FC_layers.append(nn.Linear(input_dim // 2 ** L, output_dim, bias=True))
        self.FC_layers = nn.ModuleList(list_FC_layers)
        self.L = L

    def forward(self, x):
        y = x
        for l in range(self.L):
            y = self.FC_layers[l](y)
            y = F.relu(y)
        y = self.FC_layers[self.L](y)
        return y

class GPR_prop(MessagePassing):
    '''
    GPRGNN, from original repo https://github.com/jianhao2016/GPRGNN
    propagation class for GPR_GNN
    '''

    def __init__(self, K, alpha, Init, Gamma=None, bias=True, **kwargs):
        super(GPR_prop, self).__init__(aggr='add', **kwargs)
        self.K = K
        self.Init = Init
        self.alpha = alpha

        assert Init in ['SGC', 'PPR', 'NPPR', 'Random', 'WS']
        if Init == 'SGC':
            # SGC-like
            TEMP = 0.0*np.ones(K+1)
            TEMP[alpha] = 1.0
        elif Init == 'PPR':
            # PPR-like
            TEMP = alpha*(1-alpha)**np.arange(K+1)
            TEMP[-1] = (1-alpha)**K
        elif Init == 'NPPR':
            # Negative PPR
            TEMP = (alpha)**np.arange(K+1)
            TEMP = TEMP/np.sum(np.abs(TEMP))
        elif Init == 'Random':
            # Random
            bound = np.sqrt(3/(K+1))
            TEMP = np.random.uniform(-bound, bound, K+1)
            TEMP = TEMP/np.sum(np.abs(TEMP))
        elif Init == 'WS':
            # Specify Gamma
            TEMP = Gamma

        self.temp = nn.Parameter(torch.tensor(TEMP))

    def reset_parameters(self):
        nn.init.zeros_(self.temp)
        for k in range(self.K+1):
            self.temp.data[k] = self.alpha*(1-self.alpha)**k
        self.temp.data[-1] = (1-self.alpha)**self.K

    def forward(self, x, edge_index, edge_weight=None):
        if isinstance(edge_index, torch.Tensor):
            edge_index, norm = gcn_norm(
                edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype)
        elif isinstance(edge_index, SparseTensor):
            edge_index = gcn_norm(
                edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype)
            norm = None

        hidden = x*(self.temp[0])
        for k in range(self.K):
            x = self.propagate(edge_index, x=x, norm=norm)
            gamma = self.temp[k+1]
            hidden = hidden + gamma*x
        return hidden

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={}, temp={})'.format(self.__class__.__name__, self.K,
                                          self.temp)


class GPRGNN(nn.Module):
    """GPRGNN, from original repo https://github.com/jianhao2016/GPRGNN"""

    def __init__(self, dataset, args):
        super(GPRGNN, self).__init__()

        Init='PPR'
        dprate=.5
        dropout=.5
        K=args.gprgnn_k
        alpha= args.gprgnn_alpha
        Gamma=None
        ppnp='GPR_prop'
        self.lin1 = nn.Linear(dataset.num_features, args.hidden_dim)
        self.lin2 = nn.Linear(args.hidden_dim, dataset.num_classes)

        if ppnp == 'PPNP':
            self.prop1 = APPNP(K, alpha)
        elif ppnp == 'GPR_prop':
            self.prop1 = GPR_prop(K, alpha, Init, Gamma)

        self.Init = Init
        self.dprate = dprate
        self.dropout = dropout

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.prop1.reset_parameters()

    def forward(self, data, data_loader= None):
        x, edge_index = data.x, data.edge_index

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)

        if self.dprate == 0.0:
            x = self.prop1(x, edge_index)
            return F.log_softmax(x, dim=1)
        else:
            x = F.dropout(x, p=self.dprate, training=self.training)
            x = self.prop1(x, edge_index)
            return x  #F.log_softmax(x, dim=1)


class HGCN(nn.Module):
    def __init__(self,dataset, args):
        super(HGCN, self).__init__()
        self.args = args
        self.lin1 = nn.Linear(dataset.num_features, args.hidden_dim)
        self.lin = nn.Linear(args.hidden_dim *5,dataset.num_classes)

    def forward(self, data, data_loader = None):

        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        edge_index, edge_weight = gcn_norm(edge_index, edge_weight)

        adj_coo = to_scipy_sparse_matrix(edge_index)
        adj_row = adj_coo.row
        adj_col = adj_coo.col
        adj_value = edge_weight.detach().cpu().numpy()
        # print(adj_value)
        # raise exception("pause")
        adj_size = adj_coo.shape
        edge_index = torch_sparse.SparseTensor(sparse_sizes=[adj_size[0], adj_size[1]], row=torch.tensor(adj_row, dtype=torch.long),
                                        col=torch.tensor(adj_col, dtype=torch.long),
                                        value=torch.tensor(adj_value, dtype=torch.float32)).to(data.x.device)
        temp = self.lin1(x)
        temp = F.relu(temp)
        temp1 = torch_sparse.matmul(edge_index,temp)
        temp1 =torch.cat((temp,temp1),dim=1)
        temp2 = torch_sparse.matmul(edge_index,temp1)
        temp = torch.cat((temp,temp1,temp2),dim=1)
        temp = F.dropout(temp,p=self.args.h2gcn_dropout)
        ans = self.lin(temp)

        return ans #F.log_softmax(ans, dim=1)

class GT_Core(nn.Module):
    """Implements Graph Transforme equation."""

    def __init__(self, data, args):
        super().__init__()

        self.args = args

        in_channels = data.num_features
        num_classes = data.num_classes
        hidden_channels = args.hidden_dim
        ffn_hidden_dim =  args.hidden_dim
        num_layers = args.num_layers
        heads = args.num_attn_heads
        ffn =  args.ffn
        layer_norm = args.layer_norm
        batch_norm = args.batch_norm
        self.dropout_attn = args.dropout_attn
        self.dropout_ffn = args.dropout_ffn
        kv_conv = args.kv_conv
        relax_attn= args.relax_attn

        self.ffn = ffn
        self.residual = args.residual
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        
        self.input_linear = nn.Linear(in_features=in_channels, out_features=hidden_channels)        
        self.output_linear = nn.Linear(in_features=hidden_channels * 2, out_features=hidden_channels)
        self.dropout = nn.Dropout(p=self.dropout_attn)   
        # self.gcn = GCNConv(in_channels,
        #                     hidden_channels,
        #                     cached= True,
        #                     add_self_loops = True,
        #                     normalize = True)     
        # 1. Multi-head Attention
        self.convs = torch.nn.ModuleList()        
        for i in range(1, num_layers + 1):
            if args.residual:
                in_channels = hidden_channels
            conv = GraphformerConv_tree(in_channels,
                                        hidden_channels,
                                        heads,
                                        concat=True,
                                        dropout=self.dropout_attn,
                                        conv= kv_conv,
                                        relaxed_attention_weight = relax_attn)
            self.convs.append(conv)
            in_channels = hidden_channels


        self.act = nn.GELU()
        self.MLP_layer = MLPReadout(hidden_channels, num_classes)
        
        if self.layer_norm:
            self.layer_norm1_h = nn.LayerNorm(hidden_channels)

        if self.batch_norm:
            self.batch_norm1_h = nn.BatchNorm1d(hidden_channels)

        # 3. FFN
        self.FFN_h_layer1 = nn.Linear(hidden_channels, ffn_hidden_dim)
        self.FFN_h_layer2 = nn.Linear(ffn_hidden_dim, hidden_channels)

        # 2. Residudal and Normalization
        if self.layer_norm:
            self.layer_norm2_h = nn.LayerNorm(hidden_channels)

        if self.batch_norm:
            self.batch_norm2_h = nn.BatchNorm1d(hidden_channels)        


    def get_edge_index(self, labeled_set, unlabeled_set, num_nodes, args):
        assignment_edge_list = []
        subset = torch.tensor(unlabeled_set).to(device = args.device)
        for i, data in enumerate(labeled_set):
            
            query_node = subset.new_full((subset.shape[0], ), data).to(device = args.device)
            key_node = subset
            new_edge_index = torch.vstack((key_node, query_node))
            assignment_edge_list.append(new_edge_index)
            
        assignment_edge_index = torch.cat(assignment_edge_list, 1).long()

        return assignment_edge_index

    def forward(self, data, args):
        
        x, original_edge_index = data.x, data.edge_index
        data.assignment_edge_index = self.get_edge_index(data.labeled_set, data.unlabeled_set, data.num_nodes, args)

        if args.residual:
            x = self.input_linear(x)
            x = self.dropout(x)
            x = self.act(x)        
        # x = F.relu(self.gcn(x, original_edge_index))
        # x = self.dropout(x)
        for conv in self.convs:
            message, Attn =  conv(x, data.assignment_edge_index, original_edge_index, args)
           
            if self.residual:
                x = x + message
            else:
                x = message

            if self.layer_norm:
                x = self.layer_norm1_h(x)

            x_1 = x

            if self.ffn:
                x = self.FFN_h_layer1(x)
                x = F.relu(x)
                x = F.dropout(x, self.dropout_ffn, training=self.training)
                x = self.FFN_h_layer2(x)

            if self.residual:
                x = x_1 + x # residual connection

            if self.layer_norm:
                x = self.layer_norm2_h(x)

            # x = torch.cat([x, message], axis=1)

            # x = self.output_linear(x)
            # x = self.dropout(x)
        # x = self.output_normalization(x)
        x = self.MLP_layer(x)
        return x, Attn

class GraphformerConv_tree(MessagePassing):
    r"""The graph transformer operator from the `"Masked Label Prediction:
    Unified Message Passing Model for Semi-Supervised Classification"
    <https://arxiv.org/abs/2009.03509>`_ paper


    Args:
        in_channels (int or tuple): Size of each input sample, or :obj:`-1` to
            derive the size from the first input(s) to the forward method.
            A tuple corresponds to the sizes of source and target
            dimensionalities.
        out_channels (int): Size of each output sample.
        heads (int, optional): Number of multi-head-attentions.
            (default: :obj:`1`)
    """
    _alpha: OptTensor

    def __init__(
        self,
        # dim: int,
        in_channels,
        hidden_dim,
        heads: int = 1,
        concat: bool = True,
        beta: bool = False,
        dropout: float = 0.,
        edge_dim: Optional[int] = None,
        bias: bool = True,
        root_weight: bool = False,
        conv = "linear",
        relaxed_attention_weight = 0,
        **kwargs,
    ):
        kwargs.setdefault('aggr', 'add')
        super(GraphformerConv_tree, self).__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.out_channels = hidden_dim // self.heads
        
        self.beta = beta and root_weight
        self.root_weight = root_weight
        self.concat = concat
        self.dropout = dropout
        self.edge_dim = edge_dim
        self._alpha = None
        self.relaxed_attention_weight =  relaxed_attention_weight
        self.conv = conv

        self.add_self_loops = True


        if isinstance(hidden_dim, int):
            in_channels = (hidden_dim, hidden_dim)
            
        self.lin_query = Linear(in_channels[1], hidden_dim)

        self.lin_key, self.lin_value = self.get_fc_kv(in_channels[0],
                                                        hidden_dim,
                                                        conv)
        self.lin_query_c = Linear(hidden_dim, hidden_dim)


        self.lin_key_c, self.lin_value_c = self.get_fc_kv(hidden_dim,
                                                        hidden_dim,
                                                        "linear")



        if edge_dim is not None:
            self.lin_edge = Linear(edge_dim, hidden_dim, bias=False)
        else:
            self.lin_edge = self.register_parameter('lin_edge', None)

        if concat:
            self.lin_skip = Linear(in_channels[1], hidden_dim,
                                   bias=bias)
            if self.beta:
                self.lin_beta = Linear(3 * self.heads * self.out_channels, 1, bias=False)
            else:
                self.lin_beta = self.register_parameter('lin_beta', None)
        else:
            self.lin_skip = Linear(in_channels[1], self.out_channels, bias=bias)
            if self.beta:
                self.lin_beta = Linear(3 * self.out_channels, 1, bias=False)
            else:
                self.lin_beta = self.register_parameter('lin_beta', None)

        if conv == 'gcn':
            self.gcn = GCNConv(self.in_channels,
                             self.hidden_dim,
                             cached= True,
                             add_self_loops = True,
                             normalize = True)
        self.linear = nn.Linear(in_features=self.in_channels, out_features=self.hidden_dim)        
        self.reset_parameters()

    def reset_parameters(self):
        self.lin_key.reset_parameters()
        self.lin_query.reset_parameters()
        self.lin_value.reset_parameters()
        if self.edge_dim:
            self.lin_edge.reset_parameters()
        self.lin_skip.reset_parameters()
        if self.beta:
            self.lin_beta.reset_parameters()

    def get_fc_kv(self, dim_K, dim_V, conv):

        if conv == 'gcn':

            fc_k = GCNConv(dim_K, dim_V)
            fc_v = GCNConv(dim_K, dim_V)

        elif conv == 'gin':

            fc_k = GINConv(
                nn.Sequential(
                    nn.Linear(dim_K, dim_K),
                    nn.ReLU(),
                    nn.Linear(dim_K, dim_V),
                    nn.ReLU(),
                    nn.LayerNorm(dim_V),
            ), train_eps=False)

            fc_v = GINConv(
                nn.Sequential(
                    nn.Linear(dim_K, dim_K),
                    nn.ReLU(),
                    nn.Linear(dim_K, dim_V),
                    nn.ReLU(),
                    nn.LayerNorm(dim_V),
            ), train_eps=False)

        elif conv == 'linear':

            fc_k = Linear(dim_K, dim_V)
            fc_v = Linear(dim_K, dim_V)

        return fc_k, fc_v
    
    def N_to_C(self, x: Union[Tensor, PairTensor], edge_index: Adj, original_edge_index, args,
                edge_attr: OptTensor = None, return_attention_weights=None):
        # type: (Union[Tensor, PairTensor], Tensor, OptTensor, NoneType) -> Tensor  # noqa
        # type: (Union[Tensor, PairTensor], SparseTensor, OptTensor, NoneType) -> Tensor  # noqa
        # type: (Union[Tensor, PairTensor], Tensor, OptTensor, bool) -> Tuple[Tensor, Tuple[Tensor, Tensor]]  # noqa
        # type: (Union[Tensor, PairTensor], SparseTensor, OptTensor, bool) -> Tuple[Tensor, SparseTensor]  # noqa
        r"""
        Args:
            return_attention_weights (bool, optional): If set to :obj:`True`,
                will additionally return the tuple
                :obj:`(edge_index, attention_weights)`, holding the computed
                attention weights for each edge. (default: :obj:`None`)
        """

        H, C = self.heads, self.out_channels

        if isinstance(x, Tensor):
            x: PairTensor = (x, x)

        query = self.lin_query(x[1]) #.view(-1, H, C)


        if self.conv in ["gcn", "gin"]:
            value = self.lin_value(x[0], original_edge_index)
            key = self.lin_key(x[0], original_edge_index)

        else:
            value = self.lin_value(x[0])
            key = self.lin_key(x[0])

        key = key.view(-1, H, C)
        value = value.view(-1, H, C)
        query = query.view(-1, H, C)

        # (row, col) = edge_index
        # edge_index = torch.cat((edge_index, torch.stack([col, row], dim=0)), 1)

        if args.NN_prop == "add_local":
            edge_index = torch.cat((edge_index, original_edge_index), dim=1)
            
        if args.add_self_loops:
            edge_index, _ = add_self_loops(edge_index) 
            # query_loop = torch.stack([torch.tensor(list(set(col.tolist()))), torch.tensor(list(set(col.tolist())))])
            # edge_index = torch.cat((edge_index, query_loop.cuda()), 1)
        # propagate_type: (query: Tensor, key:Tensor, value: Tensor, edge_attr: OptTensor) # noqa
        out, Attn = self.propagate(edge_index, query=query, key=key, value=value,
                             edge_attr=edge_attr, size=None)

        alpha = self._alpha
        self._alpha = None

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        if self.root_weight:
            print("Execute Skipping!")
            x_r = self.lin_skip(x[1])
            if self.lin_beta is not None:
                beta = self.lin_beta(torch.cat([out, x_r, out - x_r], dim=-1))
                beta = beta.sigmoid()
                out = beta * x_r + (1 - beta) * out
            else:
                out += x_r

        if isinstance(return_attention_weights, bool):
            assert alpha is not None
            if isinstance(edge_index, Tensor):
                return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo')
        else:
            return out, Attn

        
    def forward(self, x: Union[Tensor, PairTensor], assignment_edge_index: Adj, original_edge_index, args,
                edge_attr: OptTensor = None, return_attention_weights=None):
        if args.data in ["Cornell", "Texas", "Wisconsin", "Actor", "squirrel", "roman-empire"]:
            x = self.linear(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        else:
            x = F.relu(self.gcn(x, original_edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        C_fts, Attn = self.N_to_C(x, assignment_edge_index, original_edge_index, args)


        return C_fts, Attn

    def propagate(self, edge_index: Adj, size: Size = None, **kwargs):
        r"""The initial call to start propagating messages.

        Args:
            edge_index (torch.Tensor or SparseTensor): A :class:`torch.Tensor`,
                a :class:`torch_sparse.SparseTensor` or a
                :class:`torch.sparse.Tensor` that defines the underlying
                graph connectivity/message passing flow.
                :obj:`edge_index` holds the indices of a general (sparse)
                assignment matrix of shape :obj:`[N, M]`.
                If :obj:`edge_index` is a :obj:`torch.Tensor`, its :obj:`dtype`
                should be :obj:`torch.long` and its shape needs to be defined
                as :obj:`[2, num_messages]` where messages from nodes in
                :obj:`edge_index[0]` are sent to nodes in :obj:`edge_index[1]`
                (in case :obj:`flow="source_to_target"`).
                If :obj:`edge_index` is a :class:`torch_sparse.SparseTensor` or
                a :class:`torch.sparse.Tensor`, its sparse indices
                :obj:`(row, col)` should relate to :obj:`row = edge_index[1]`
                and :obj:`col = edge_index[0]`.
                The major difference between both formats is that we need to
                input the *transposed* sparse adjacency matrix into
                :meth:`propagate`.
            size ((int, int), optional): The size :obj:`(N, M)` of the
                assignment matrix in case :obj:`edge_index` is a
                :class:`torch.Tensor`.
                If set to :obj:`None`, the size will be automatically inferred
                and assumed to be quadratic.
                This argument is ignored in case :obj:`edge_index` is a
                :class:`torch_sparse.SparseTensor` or
                a :class:`torch.sparse.Tensor`. (default: :obj:`None`)
            **kwargs: Any additional data which is needed to construct and
                aggregate messages, and to update node embeddings.
        """
        decomposed_layers = 1 if self.explain else self.decomposed_layers

        for hook in self._propagate_forward_pre_hooks.values():
            res = hook(self, (edge_index, size, kwargs))
            if res is not None:
                edge_index, size, kwargs = res

        size = self._check_input(edge_index, size)

        # Run "fused" message and aggregation (if applicable).
        if is_sparse(edge_index) and self.fuse and not self.explain:
            coll_dict = self._collect(self._fused_user_args, edge_index, size,
                                      kwargs)

            msg_aggr_kwargs = self.inspector.distribute(
                'message_and_aggregate', coll_dict)
            for hook in self._message_and_aggregate_forward_pre_hooks.values():
                res = hook(self, (edge_index, msg_aggr_kwargs))
                if res is not None:
                    edge_index, msg_aggr_kwargs = res
            out = self.message_and_aggregate(edge_index, **msg_aggr_kwargs)
            for hook in self._message_and_aggregate_forward_hooks.values():
                res = hook(self, (edge_index, msg_aggr_kwargs), out)
                if res is not None:
                    out = res

            update_kwargs = self.inspector.distribute('update', coll_dict)
            out = self.update(out, **update_kwargs)

        else:  # Otherwise, run both functions in separation.
            if decomposed_layers > 1:
                user_args = self._user_args
                decomp_args = {a[:-2] for a in user_args if a[-2:] == '_j'}
                decomp_kwargs = {
                    a: kwargs[a].chunk(decomposed_layers, -1)
                    for a in decomp_args
                }
                decomp_out = []

            for i in range(decomposed_layers):
                if decomposed_layers > 1:
                    for arg in decomp_args:
                        kwargs[arg] = decomp_kwargs[arg][i]

                coll_dict = self._collect(self._user_args, edge_index, size,
                                          kwargs)

                msg_kwargs = self.inspector.distribute('message', coll_dict)
                for hook in self._message_forward_pre_hooks.values():
                    res = hook(self, (msg_kwargs, ))
                    if res is not None:
                        msg_kwargs = res[0] if isinstance(res, tuple) else res
                out, Attn = self.message(**msg_kwargs)
                for hook in self._message_forward_hooks.values():
                    res = hook(self, (msg_kwargs, ), out)
                    if res is not None:
                        out = res

                if self.explain:
                    explain_msg_kwargs = self.inspector.distribute(
                        'explain_message', coll_dict)
                    out = self.explain_message(out, **explain_msg_kwargs)

                aggr_kwargs = self.inspector.distribute('aggregate', coll_dict)
                for hook in self._aggregate_forward_pre_hooks.values():
                    res = hook(self, (aggr_kwargs, ))
                    if res is not None:
                        aggr_kwargs = res[0] if isinstance(res, tuple) else res

                out = self.aggregate(out, **aggr_kwargs)

                for hook in self._aggregate_forward_hooks.values():
                    res = hook(self, (aggr_kwargs, ), out)
                    if res is not None:
                        out = res

                update_kwargs = self.inspector.distribute('update', coll_dict)
                out = self.update(out, **update_kwargs)

                if decomposed_layers > 1:
                    decomp_out.append(out)

            if decomposed_layers > 1:
                out = torch.cat(decomp_out, dim=-1)

        for hook in self._propagate_forward_hooks.values():
            res = hook(self, (edge_index, size, kwargs), out)
            if res is not None:
                out = res

        return out, Attn

    
    def message(self, query_i: Tensor, key_j: Tensor, value_j: Tensor,
                edge_attr: OptTensor, index: Tensor, ptr: OptTensor,
                size_i: Optional[int]) -> Tensor:

        if self.lin_edge is not None:
            assert edge_attr is not None
            edge_attr = self.lin_edge(edge_attr).view(-1, self.heads,
                                                      self.out_channels)
            key_j += edge_attr


        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.out_channels)
        alpha = softmax(alpha, index, ptr, size_i)
        
        N = maybe_num_nodes(index, size_i)
        src_max = scatter(alpha, index, 0, dim_size=N, reduce='max')
        src_max = src_max.index_select(0, index)
        out = (alpha - src_max).exp()
        out_sum = scatter(out, index, 0, dim_size=N, reduce='sum')
        out_sum = out_sum.index_select(0, index)
        
        self._alpha = alpha

        if self.training and self.relaxed_attention_weight > 0:
            alpha = (
                1.0 - self.relaxed_attention_weight
            ) * alpha + self.relaxed_attention_weight / value_j.size(0)

        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        out = value_j
        if edge_attr is not None:
            out += edge_attr

        out *= alpha.view(-1, self.heads, 1)
        return out, self._alpha
    

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')


class GT_Core_Cosine(GT_Core):
    """Ablation: same GCN backbone + classification as GT_Core, but node selection
    uses cosine similarity between GCN-encoded features instead of learned Q/K attention.
    This isolates the contribution of the learned attention score within the same framework.
    """

    def forward(self, data, args):
        x, original_edge_index = data.x, data.edge_index
        data.assignment_edge_index = self.get_edge_index(
            data.labeled_set, data.unlabeled_set, data.num_nodes, args)

        if args.residual:
            x = self.input_linear(x)
            x = self.dropout(x)
            x = self.act(x)

        # Skip N_to_C (assignment-based message passing + learned attention).
        # Use GCN encoding directly for both classification and selection scoring.
        gcn_x = None
        for conv in self.convs:
            gcn_x = F.relu(conv.gcn(x, original_edge_index))
            gcn_x = F.dropout(gcn_x, p=conv.dropout, training=self.training)

            if self.residual:
                x = x + gcn_x
            else:
                x = gcn_x

            if self.layer_norm:
                x = self.layer_norm1_h(x)

        # Cosine similarity on GCN features for node selection (reuse gcn_x, no extra pass).
        edge_index = data.assignment_edge_index
        src = F.normalize(x[edge_index[0]], dim=-1)
        tgt = F.normalize(x[edge_index[1]], dim=-1)
        cosine_attn = (src * tgt).sum(dim=-1)          # [num_edges]
        cosine_attn = cosine_attn.unsqueeze(-1).expand(
            -1, args.num_attn_heads).contiguous()       # [num_edges, heads]

        x = self.MLP_layer(x)
        return x, cosine_attn