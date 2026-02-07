import torch

def cox_recurrence_loss(risk_scores, recurrence_times, recurrence_indicators, gate_weights, lambda_reg=0.01):
    """
    适配复发预测的Cox比例风险损失
    Args:
        risk_scores: 模型输出的复发风险分数
        recurrence_times: 复发时间（月）
        recurrence_indicators: 复发状态（1=复发，0=删失）
        gate_weights: 门控权重（用于正则）
        lambda_reg: 正则系数
    """
    # 按复发时间降序排序（Cox模型要求）
    sorted_idx = torch.argsort(-recurrence_times)
    risk_scores = risk_scores[sorted_idx]
    recurrence_indicators = recurrence_indicators[sorted_idx]
    
    # 计算Cox核心损失
    log_cumsum_hazard = torch.logcumsumexp(risk_scores, dim=0)
    cox_loss = -torch.mean((risk_scores - log_cumsum_hazard) * recurrence_indicators)
    
    # 门控权重正则（防止过拟合，提升可解释性）
    gate_reg = lambda_reg * torch.mean(torch.abs(gate_weights))
    
    return cox_loss + gate_reg