# 修复后的zero-shot测试代码
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
from rouge_score import rouge_scorer
from tqdm import tqdm

# 全局变量初始化
cross_domain_results = []

def load_target_dataset():
    """加载目标数据集 - 需要根据实际情况实现"""
    # 这里需要根据你的实际数据集实现
    # 示例：返回测试数据集
    from datasets import load_dataset
    dataset = load_dataset("abisee/cnn_dailymail", "3.0.0")
    return dataset['test'], None, None

def test_trained_model(method_name, adapter_path):
    """测试训练好的模型 - 修复版本"""
    print(f"\n=== 测试 {method_name} ===")
    
    # 加载数据集
    zero_shot_test, _, _ = load_target_dataset()
    
    # 加载模型组件
    print("加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("t5-base")
    
    print("加载基础模型...")
    base_model = AutoModelForSeq2SeqLM.from_pretrained("t5-base")
    
    print("加载LoRA适配器...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # 设备配置
    if torch.cuda.is_available(): 
        model = model.cuda()
        print("模型已移动到GPU")
    else:
        print("使用CPU")
    
    # 只对evaluate_cross_domain_rouge的主循环加进度条
    def evaluate_with_progress(model, tokenizer, dataset, num_samples=500):
        preds, refs = [], []
        scorer = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
        num_samples = min(num_samples, len(dataset))
        
        # tqdm要包在range(num_samples)外面，避免dataset.select(range(num_samples))每次都新建dataset
        for idx in tqdm(range(num_samples), desc="Zero-shot测试中", ncols=80):
            sample = dataset[idx]
            input_text = "summarize: " + sample["article"]
            ref_text = sample["highlights"]
            inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(**inputs, max_length=128, num_beams=4, use_cache=False)
            
            preds.append(tokenizer.decode(outputs[0], skip_special_tokens=True))
            refs.append(ref_text)
        
        # 计算ROUGE分数
        rouge_scores = {k:0 for k in ['rouge1','rouge2','rougeL']}
        for p,r in zip(preds,refs):
            s = scorer.score(r,p)
            for k in rouge_scores: 
                rouge_scores[k]+=s[k].fmeasure
        
        for k in rouge_scores: 
            rouge_scores[k]/=len(preds)
        
        return rouge_scores

    # 执行评估
    print("开始zero-shot评估...")
    zero_shot_rouge = evaluate_with_progress(model, tokenizer, zero_shot_test)
    
    # 计算参数统计
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    # GPU内存统计
    gpu_memory = torch.cuda.max_memory_allocated()/1024**3 if torch.cuda.is_available() else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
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
    
    # 清理GPU内存
    if torch.cuda.is_available():
        del model
        torch.cuda.empty_cache()
    
    return result

# 使用示例（只有在调用时才会执行）
if __name__ == "__main__":
    # 示例调用
    # result = test_trained_model("LoRA-BART", "./bart_lora_final")
    print("函数已定义，调用 test_trained_model(method_name, adapter_path) 来执行测试")