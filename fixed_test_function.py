# 修复版本的测试函数
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
from tqdm import tqdm
from rouge_score import rouge_scorer
from datasets import load_dataset

def load_target_dataset():
    """加载目标数据集 - 基于您的notebook"""
    dataset = load_dataset("abisee/cnn_dailymail", "3.0.0")
    return dataset['test'], dataset['validation'], dataset['train']

def test_trained_model_fixed(method_name, adapter_path):
    """修复版本的模型测试函数"""
    print(f"\n=== 测试 {method_name} ===")
    
    # 初始化结果列表（如果不存在）
    if 'cross_domain_results' not in globals():
        global cross_domain_results
        cross_domain_results = []
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    try:
        # 加载数据集
        zero_shot_test, _, _ = load_target_dataset()
        
        # 加载tokenizer和模型
        print("加载模型中...")
        tokenizer = AutoTokenizer.from_pretrained("t5-base")
        base_model = AutoModelForSeq2SeqLM.from_pretrained("t5-base")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        
        # 设备配置
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()  # 设置为评估模式
        
        print(f"使用设备: {device}")
        
        # 评估函数
        def evaluate_with_progress(model, tokenizer, dataset, num_samples=500):
            preds, refs = [], []
            scorer = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
            num_samples = min(num_samples, len(dataset))
            
            # 使用更小的批次避免内存问题
            batch_size = 1
            
            for idx in tqdm(range(num_samples), desc="Zero-shot测试中", ncols=80):
                try:
                    sample = dataset[idx]
                    input_text = "summarize: " + sample["article"]
                    ref_text = sample["highlights"]
                    
                    # 限制输入长度
                    if len(input_text) > 2000:
                        input_text = input_text[:2000]
                    
                    inputs = tokenizer(
                        input_text, 
                        return_tensors="pt", 
                        truncation=True, 
                        max_length=512,
                        padding=True
                    ).to(device)
                    
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs, 
                            max_length=128, 
                            num_beams=4, 
                            use_cache=False,
                            pad_token_id=tokenizer.pad_token_id,
                            do_sample=False
                        )
                    
                    pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    preds.append(pred_text)
                    refs.append(ref_text)
                    
                    # 每10个样本清理一次缓存
                    if idx % 10 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        
                except Exception as e:
                    print(f"样本 {idx} 处理失败: {e}")
                    continue
            
            # 计算ROUGE分数
            rouge_scores = {k: 0 for k in ['rouge1','rouge2','rougeL']}
            for p, r in zip(preds, refs):
                try:
                    s = scorer.score(r, p)
                    for k in rouge_scores: 
                        rouge_scores[k] += s[k].fmeasure
                except:
                    continue
            
            for k in rouge_scores: 
                rouge_scores[k] /= len(preds) if preds else 1
                
            return rouge_scores

        # 运行评估
        zero_shot_rouge = evaluate_with_progress(model, tokenizer, zero_shot_test)
        
        # 计算参数统计
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        
        # GPU内存使用
        gpu_memory = None
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / 1024**3
        
        # 构建结果
        result = {
            "method": method_name,
            "zero_shot_rouge1": round(zero_shot_rouge['rouge1'], 4),
            "zero_shot_rouge2": round(zero_shot_rouge['rouge2'], 4),
            "zero_shot_rougeL": round(zero_shot_rouge['rougeL'], 4),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "gpu_memory": round(gpu_memory, 2) if gpu_memory else None
        }
        
        cross_domain_results.append(result)
        
        print(f"测试完成: {result}")
        return result
        
    except Exception as e:
        print(f"测试过程中出错: {e}")
        return None
        
    finally:
        # 清理资源
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 删除模型释放内存
        if 'model' in locals():
            del model
        if 'base_model' in locals():
            del base_model
        if 'tokenizer' in locals():
            del tokenizer

# 使用示例（但不要直接运行）
# result = test_trained_model_fixed("LoRA-BART", "./bart_lora_final")