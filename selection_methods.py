import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
# Custom
from config import *
# from models.query_models import VAE, Discriminator, GCN
from data.sampler import SubsetSequentialSampler
from kcenterGreedy import kCenterGreedy
# import kmedoids
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans

from torch_geometric.utils import add_self_loops, to_dense_adj, to_scipy_sparse_matrix

def BCEAdjLoss(scores, lbl, nlbl, l_adj):
    lnl = torch.log(scores[lbl])
    lnu = torch.log(1 - scores[nlbl])
    labeled_score = torch.mean(lnl) 
    unlabeled_score = torch.mean(lnu)
    bce_adj_loss = -labeled_score - l_adj*unlabeled_score
    return bce_adj_loss

def sample_mask(idx, l):
    """Create mask."""
    mask = np.zeros(l)
    mask[idx] = 1
    return torch.tensor(mask, dtype=torch.bool)

def aff_to_adj(x, y=None):
    x = x.detach().cpu().numpy()
    adj = np.matmul(x, x.transpose())
    adj +=  -1.0*np.eye(adj.shape[0])
    adj_diag = np.sum(adj, axis=0) #rowise sum
    adj = np.matmul(adj, np.diag(1/adj_diag))
    adj = adj + np.eye(adj.shape[0])
    adj = torch.Tensor(adj).cuda()

    return adj

def read_data(dataloader, labels=True):
    if labels:
        while True:
            for img, label,_ in dataloader:
                yield img, label
    else:
        while True:
            for img, _, _ in dataloader:
                yield img

def vae_loss(x, recon, mu, logvar, beta):
    mse_loss = nn.MSELoss()
    MSE = mse_loss(recon, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    KLD = KLD * beta
    return MSE + KLD

def train_vaal(models, optimizers, labeled_dataloader, unlabeled_dataloader, cycle):
    
    vae = models['vae']
    discriminator = models['discriminator']
    vae.train()
    discriminator.train()
    with torch.cuda.device(CUDA_VISIBLE_DEVICES):
        vae = vae.cuda()
        discriminator = discriminator.cuda()
    
    adversary_param = 1
    beta          = 1
    num_adv_steps = 1
    num_vae_steps = 2

    bce_loss = nn.BCELoss()
    
    labeled_data = read_data(labeled_dataloader)
    unlabeled_data = read_data(unlabeled_dataloader)

    train_iterations = int( (ADDENDUM*cycle+ SUBSET) * EPOCHV / BATCH )

    for iter_count in range(train_iterations):
        labeled_imgs, labels = next(labeled_data)
        unlabeled_imgs = next(unlabeled_data)[0]

        with torch.cuda.device(CUDA_VISIBLE_DEVICES):
            labeled_imgs = labeled_imgs.cuda()
            unlabeled_imgs = unlabeled_imgs.cuda()
            labels = labels.cuda()

        # VAE step
        for count in range(num_vae_steps): # num_vae_steps
            recon, _, mu, logvar = vae(labeled_imgs)
            unsup_loss = vae_loss(labeled_imgs, recon, mu, logvar, beta)
            unlab_recon, _, unlab_mu, unlab_logvar = vae(unlabeled_imgs)
            transductive_loss = vae_loss(unlabeled_imgs, 
                    unlab_recon, unlab_mu, unlab_logvar, beta)
        
            labeled_preds = discriminator(mu)
            unlabeled_preds = discriminator(unlab_mu)
            
            lab_real_preds = torch.ones(labeled_imgs.size(0))
            unlab_real_preds = torch.ones(unlabeled_imgs.size(0))
                
            with torch.cuda.device(CUDA_VISIBLE_DEVICES):
                lab_real_preds = lab_real_preds.cuda()
                unlab_real_preds = unlab_real_preds.cuda()

            dsc_loss = bce_loss(labeled_preds[:,0], lab_real_preds) + \
                       bce_loss(unlabeled_preds[:,0], unlab_real_preds)
            total_vae_loss = unsup_loss + transductive_loss + adversary_param * dsc_loss
            
            optimizers['vae'].zero_grad()
            total_vae_loss.backward()
            optimizers['vae'].step()

            # sample new batch if needed to train the adversarial network
            if count < (num_vae_steps - 1):
                labeled_imgs, _ = next(labeled_data)
                unlabeled_imgs = next(unlabeled_data)[0]

                with torch.cuda.device(CUDA_VISIBLE_DEVICES):
                    labeled_imgs = labeled_imgs.cuda()
                    unlabeled_imgs = unlabeled_imgs.cuda()
                    labels = labels.cuda()

        # Discriminator step
        for count in range(num_adv_steps):
            with torch.no_grad():
                _, _, mu, _ = vae(labeled_imgs)
                _, _, unlab_mu, _ = vae(unlabeled_imgs)
            
            labeled_preds = discriminator(mu)
            unlabeled_preds = discriminator(unlab_mu)
            
            lab_real_preds = torch.ones(labeled_imgs.size(0))
            unlab_fake_preds = torch.zeros(unlabeled_imgs.size(0))

            with torch.cuda.device(CUDA_VISIBLE_DEVICES):
                lab_real_preds = lab_real_preds.cuda()
                unlab_fake_preds = unlab_fake_preds.cuda()
            
            dsc_loss = bce_loss(labeled_preds[:,0], lab_real_preds) + \
                       bce_loss(unlabeled_preds[:,0], unlab_fake_preds)

            optimizers['discriminator'].zero_grad()
            dsc_loss.backward()
            optimizers['discriminator'].step()

            # sample new batch if needed to train the adversarial network
            if count < (num_adv_steps-1):
                labeled_imgs, _ = next(labeled_data)
                unlabeled_imgs = next(unlabeled_data)[0]

                with torch.cuda.device(CUDA_VISIBLE_DEVICES):
                    labeled_imgs = labeled_imgs.cuda()
                    unlabeled_imgs = unlabeled_imgs.cuda()
                    labels = labels.cuda()
            if iter_count % 100 == 0:
                print("Iteration: " + str(iter_count) + "  vae_loss: " + str(total_vae_loss.item()) + " dsc_loss: " +str(dsc_loss.item()))
                
def get_uncertainty(models, unlabeled_loader):
    models['backbone'].eval()
    models['module'].eval()
    with torch.cuda.device(CUDA_VISIBLE_DEVICES):
        uncertainty = torch.tensor([]).cuda()

    with torch.no_grad():
        for inputs, _, _ in unlabeled_loader:
            with torch.cuda.device(CUDA_VISIBLE_DEVICES):
                inputs = inputs.cuda()
            _, _, features = models['backbone'](inputs)
            pred_loss = models['module'](features) # pred_loss = criterion(scores, labels) # ground truth loss
            pred_loss = pred_loss.view(pred_loss.size(0))
            uncertainty = torch.cat((uncertainty, pred_loss), 0)
    
    return uncertainty.cpu()

def get_features(models, unlabeled_loader):
    models['backbone'].eval()
    
    features = torch.tensor([]).cuda()    
    with torch.no_grad():
            for inputs, _, _ in unlabeled_loader:
                inputs = inputs.cuda()
                _, features_batch, _ = models['backbone'](inputs)
                features = torch.cat((features, features_batch), 0)
            feat = features #.detach().cpu().numpy()
    return feat

def get_kcg(models, labeled_data_size, unlabeled_loader):
    models['backbone'].eval()
    with torch.cuda.device(CUDA_VISIBLE_DEVICES):
        features = torch.tensor([]).cuda()

    with torch.no_grad():
        for inputs, _, _ in unlabeled_loader:
            with torch.cuda.device(CUDA_VISIBLE_DEVICES):
                inputs = inputs.cuda()
            _, features_batch, _ = models['backbone'](inputs)
            features = torch.cat((features, features_batch), 0)
        feat = features.detach().cpu().numpy()
        new_av_idx = np.arange(SUBSET,(SUBSET + labeled_data_size))
        sampling = kCenterGreedy(feat)  
        batch = sampling.select_batch_(new_av_idx, ADDENDUM)
        other_idx = [x for x in range(SUBSET) if x not in batch]
    return  other_idx + batch

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def init_adj(data):
    edge_index, _ = add_self_loops(data.edge_index, num_nodes = data.x.size(0))
    A = to_scipy_sparse_matrix(edge_index, num_nodes = data.x.size(0))
    A = sparse_mx_to_torch_sparse_tensor(A)

    return A

def rand_prop(features, A,  drop_rate=0.):
    n = features.shape[0]
    m = features.shape[1]
    #drop_rates = torch.FloatTensor(np.ones((n,m)) * drop_rate)
    drop_rates = torch.FloatTensor(np.ones(n) * drop_rate)
    # mu = np.mean(features.cpu().numpy())
    # sigma = np.std(features.cpu().numpy())
    # delta = np.random.normal(mu, sigma, n*m)
    # delta = delta.reshape(n,-1)
    #masks = torch.bernoulli(1. - drop_rates)
    masks = torch.bernoulli(1. - drop_rates).unsqueeze(1)
    features = masks.cuda() * features
    return features    

def propagate(feature, A, order=15, drop_rate=0.1):
    #feature = F.dropout(feature, args.dropout, training=training)
    x = feature
    y = feature
    #y = torch.zeros([x.shape[0],x.shape[1]]).cuda()
    for i in range(order):
        DV = torch.sparse.sum(A, dim=[0])
        val = torch.pow(DV.values(), -0.5).cuda()
        idx = torch.stack([torch.arange(A.shape[0]), torch.arange(A.shape[0])]).cuda()
        invDV = torch.sparse_coo_tensor(idx,val,(A.size()))
        A = torch.spmm(invDV, A)
        A = torch.spmm(A, invDV)
        x = torch.spmm(A, x).detach_()
        #x = rand_prop(x, A, drop_rate)
        # print(y.add_(x))
        #y.add_(x)
        y = y + x

    return y.div_(order+1.0).detach_()
    #return x

def pagerank(edge_index, num_nodes, alpha=0.85, max_iter=100, tol=1.0e-6):
    # 将边索引转换为稀疏矩阵表示
    adj_matrix = torch.zeros((num_nodes, num_nodes))
    adj_matrix[edge_index[0], edge_index[1]] = 1

    # 计算节点度
    out_degree = adj_matrix.sum(dim=1)
    out_degree[out_degree == 0] = 1  # 避免除以零

    # 初始化PageRank分数
    x = torch.ones(num_nodes) / num_nodes

    # 开始迭代
    for i in range(max_iter):
        x_prev = x.clone()
        x = alpha * adj_matrix @ (x / out_degree) + (1 - alpha) / num_nodes

        # 检查收敛性
        if torch.sum(torch.abs(x - x_prev)) < tol:
            break

    return x

# Select the indices of the unlablled data according to the methods
def query_samples(method, data, Attn_query, pre_labels, cycle, args):

    if method == 'Random':
        arg = np.random.randint(SUBSET, size=SUBSET)
    
    if method == 'GT_Core':
        edge_index = data.assignment_edge_index
        Attn_query = Attn_query.mean(1)
        cand_index = []
        
        for i, idx in enumerate(data.unlabeled_set):
            index_list = torch.where(edge_index[0]==idx)[0]
            Attn = Attn_query[index_list].cpu()
            cand_index.append({"idx":idx, "dis":Attn.max().item()})

        sorted_cand_list = sorted(cand_index, key=lambda x: x["dis"])
        batch = [x["idx"] for x in sorted_cand_list[:args.grow_num]]

        data.labeled_set = np.hstack((data.labeled_set, np.array(batch)))
        data.labeled_mask = sample_mask(data.labeled_set, data.y.shape[0])
        data.unlabeled_set = np.setdiff1d(np.array(data.unlabeled_set), np.array(batch))        
        

    if method == 'GT_Core_Cosine':
        edge_index = data.assignment_edge_index
        Attn_query = Attn_query.mean(1)
        cand_index = []

        for i, idx in enumerate(data.unlabeled_set):
            index_list = torch.where(edge_index[0]==idx)[0]
            Attn = Attn_query[index_list].cpu()
            cand_index.append({"idx":idx, "dis":Attn.max().item()})

        sorted_cand_list = sorted(cand_index, key=lambda x: x["dis"])
        batch = [x["idx"] for x in sorted_cand_list[:args.grow_num]]

        data.labeled_set = np.hstack((data.labeled_set, np.array(batch)))
        data.labeled_mask = sample_mask(data.labeled_set, data.y.shape[0])
        data.unlabeled_set = np.setdiff1d(np.array(data.unlabeled_set), np.array(batch))

    if (method == 'UncertainGCN') or (method == 'CoreGCN'):
        # # Create unlabeled dataloader for the unlabeled subset
        # # unlabeled_loader = DataLoader(data_unlabeled, batch_size=BATCH, 
        # #         sampler=SubsetSequentialSampler(subset+labeled_set), # more convenient if we maintain the order of subset
        # #                             pin_memory=True)
        # binary_labels = torch.cat((torch.zeros([SUBSET, 1]),(torch.ones([len(labeled_set),1]))),0)


        # features = get_features(model, unlabeled_loader)
        # features = nn.functional.normalize(features)
        # adj = aff_to_adj(features)

        # gcn_module = GCN(nfeat=features.shape[1],
        #                  nhid=args.hidden_units,
        #                  nclass=1,
        #                  dropout=args.dropout_rate).cuda()
                                
        # models      = {'gcn_module': gcn_module}

        # optim_backbone = optim.Adam(models['gcn_module'].parameters(), lr=LR_GCN, weight_decay=WDECAY)
        # optimizers = {'gcn_module': optim_backbone}

        # lbl = np.arange(SUBSET, SUBSET+(cycle+1)*ADDENDUM, 1)
        # nlbl = np.arange(0, SUBSET, 1)
        
        # ############
        # for _ in range(200):

        #     optimizers['gcn_module'].zero_grad()
        #     outputs, _, _ = models['gcn_module'](features, adj)
        #     lamda = args.lambda_loss 
        #     loss = BCEAdjLoss(outputs, lbl, nlbl, lamda)
        #     loss.backward()
        #     optimizers['gcn_module'].step()


        # models['gcn_module'].eval()
        with torch.no_grad():
        #     with torch.cuda.device(CUDA_VISIBLE_DEVICES):
        #         inputs = features.cuda()
        #         labels = binary_labels.cuda()
        #     scores, _, feat = models['gcn_module'](inputs, adj)
            
            if method == "CoreGCN":
                features = logits.detach().cpu().numpy()
                # data.adj = init_adj(data).cuda()
                # features = propagate(data.x, data.adj, order=args.order, drop_rate=args.drop_rate)
                new_av_idx = torch.where(data.labeled_set==True)[0].cpu().numpy()
                sampling2 = kCenterGreedy(features, unlabeled_set)  
                #batch2 = sampling2.select_batch_(new_av_idx, data.num_labels_orig)
                if args.grow_method == "fts":
                    #batch2 = sampling2.select_batch(features, new_av_idx, args.grow_num, args.final_num_per_class, pre_labels)
                    #batch2 = sampling2.select_batch_unbalance(data, new_av_idx, args.grow_num, args.final_num_per_class, pre_labels,args.class_balance)                    
                    batch2 = sampling2.select_batch_(data, new_av_idx, args.grow_num, args.final_num_per_class, pre_labels,args.class_balance)
                else:                    
                    batch2 = sampling2.select_shortest_path(data, new_av_idx, args.grow_num, args.final_num_per_class, pre_labels)
                batch2 = np.array(unlabeled_set)[batch2]
                other_idx = [x for x in unlabeled_set if x not in batch2]
                arg = other_idx + batch2.tolist()
                data.labeled_set = sample_mask(np.hstack((new_av_idx,batch2)), data.y.shape[0])
                unlabeled_set = np.setdiff1d(np.array(unlabeled_set), batch2)
            else:

                s_margin = args.s_margin 
                scores_median = np.squeeze(torch.abs(scores[:SUBSET] - s_margin).detach().cpu().numpy())
                arg = np.argsort(-(scores_median))

            # print("Max confidence value: ",torch.max(scores.data))
            # print("Mean confidence value: ",torch.mean(scores.data))
            # preds = torch.round(scores)
            # correct_labeled = (preds[SUBSET:,0] == labels[SUBSET:,0]).sum().item() / ((cycle+1)*ADDENDUM)
            # correct_unlabeled = (preds[:SUBSET,0] == labels[:SUBSET,0]).sum().item() / SUBSET
            # correct = (preds[:,0] == labels[:,0]).sum().item() / (SUBSET + (cycle+1)*ADDENDUM)
            # print("Labeled classified: ", correct_labeled)
            # print("Unlabeled classified: ", correct_unlabeled)
            # print("Total classified: ", correct)
            print("Sampler Done")
    
    if method == 'CoreSet':
        # Create unlabeled dataloader for the unlabeled subset
        unlabeled_loader = DataLoader(data_unlabeled, batch_size=BATCH, 
                                    sampler=SubsetSequentialSampler(subset+labeled_set), # more convenient if we maintain the order of subset
                                    pin_memory=True)

        arg = get_kcg(model, ADDENDUM*(cycle+1), unlabeled_loader)

    if method == 'lloss':
        # Create unlabeled dataloader for the unlabeled subset
        unlabeled_loader = DataLoader(data_unlabeled, batch_size=BATCH, 
                                    sampler=SubsetSequentialSampler(subset), 
                                    pin_memory=True)

        # Measure uncertainty of each data points in the subset
        uncertainty = get_uncertainty(model, unlabeled_loader)
        arg = np.argsort(uncertainty)        

    if method == 'VAAL':
        # Create unlabeled dataloader for the unlabeled subset
        unlabeled_loader = DataLoader(data_unlabeled, batch_size=BATCH, 
                                    sampler=SubsetSequentialSampler(subset), 
                                    pin_memory=True)
        labeled_loader = DataLoader(data_unlabeled, batch_size=BATCH, 
                                    sampler=SubsetSequentialSampler(labeled_set), 
                                    pin_memory=True)
        if args.dataset == 'fashionmnist':
            vae = VAE(28,1,3)
            discriminator = Discriminator(28)
        else:
            vae = VAE()
            discriminator = Discriminator(32)
        models      = {'vae': vae, 'discriminator': discriminator}
        
        optim_vae = optim.Adam(vae.parameters(), lr=5e-4)
        optim_discriminator = optim.Adam(discriminator.parameters(), lr=5e-4)
        optimizers = {'vae': optim_vae, 'discriminator':optim_discriminator}

        train_vaal(models,optimizers, labeled_loader, unlabeled_loader, cycle+1)
        
        all_preds, all_indices = [], []

        for images, _, indices in unlabeled_loader:                       
            images = images.cuda()
            with torch.no_grad():
                _, _, mu, _ = vae(images)
                preds = discriminator(mu)

            preds = preds.cpu().data
            all_preds.extend(preds)
            all_indices.extend(indices)

        all_preds = torch.stack(all_preds)
        all_preds = all_preds.view(-1)
        # need to multiply by -1 to be able to use torch.topk 
        all_preds *= -1
        # select the points which the discriminator things are the most likely to be unlabeled
        _, arg = torch.sort(all_preds) 
    return data
